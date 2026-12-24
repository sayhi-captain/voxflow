#!/usr/bin/env python3
"""OpenAI-compatible LLM API offline labeler for Phase 6 (EOU + Backchannel).

Scores JSONL samples in parallel using any OpenAI-compatible chat completions
endpoint (e.g. local/hosted Qwen2.5/Qwen3 or DeepSeek open-weights servers):
  - mode=logprobs (or auto): requests max_tokens=1 + logprobs=True on a binary
    classification prompt (1 vs 0) and computes the exact normalized soft
    probability p_llm = exp(l_1) / (exp(l_1) + exp(l_0)).
  - mode=json (or automatic fallback when logprobs are unavailable): parses a
    compact JSON response {"label": 0|1, "prob": 0.0..1.0}.

Supports resumable execution (--resume) by skipping sample IDs already present
in --out, and bounded exponential backoff on transient HTTP 429/5xx errors.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
import re
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
import urllib.error
import urllib.request

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from schema import SemanticSample, read_jsonl  # noqa: E402


_EOU_LOGPROBS_SYSTEM = (
    "You classify whether a speaker has finished their conversational turn (end-of-utterance). "
    "Reply with a single character ONLY: '1' if the user's turn is complete, or '0' if the user "
    "paused mid-sentence, mid-thought, or mid-dictation (e.g. partial phone number, code, or address)."
)

_BC_LOGPROBS_SYSTEM = (
    "You classify overlapping user speech while a voice assistant is speaking. "
    "Reply with a single character ONLY: '1' if the overlap is a passive backchannel/continuer "
    "(e.g. 'uh-huh', 'yeah', 'no problem', '嗯', '好的', '明白') meaning keep speaking, or '0' if "
    "it is an interruption/command/correction (e.g. 'stop', 'wait', '不对', '停下', '等等', '换一个')."
)

_EOU_JSON_SYSTEM = (
    "You classify end-of-utterance turn completion. Respond with compact JSON only: "
    '{"label": 0 or 1, "prob": float in [0, 1]} where 1 means the user finished their turn '
    "and 0 means the user paused mid-utterance or mid-dictation."
)

_BC_JSON_SYSTEM = (
    "You classify overlapping speech during assistant playback. Respond with compact JSON only: "
    '{"label": 0 or 1, "prob": float in [0, 1]} where 1 means passive backchannel (keep speaking) '
    "and 0 means genuine interruption/command/correction (stop speaking)."
)

_BATCH_JSON_SYSTEM = (
    "You are an expert voice-agent turn-taking labeler. Score every item in the input JSON array.\n"
    "- If task=='eou': prob=P(user finished their turn). 0.0-0.3=mid-sentence/mid-dictation pause, "
    "0.7-1.0=complete turn, 0.35-0.65=genuinely ambiguous.\n"
    "- If task=='bc': prob=P(passive backchannel/continuer while agent speaks, keep speaking). "
    "0.0-0.3=interruption/command/direct answer to an agent question (agent must stop), "
    "0.7-1.0=passive continuer (e.g. '嗯'/'好的'/'yeah' after an agent statement).\n"
    'Output ONLY a valid JSON array: [{"id":"...","label":0|1,"prob":0.00}, ...] with no markdown or extra text.'
)

_JSON_OBJ_RE = re.compile(r"\{[^{}]*\}")
_JSON_ARR_RE = re.compile(r"\[.*\]", re.DOTALL)


def parse_batch_json_labels(text: str) -> Dict[str, Tuple[int, float]]:
    """Parse a JSON array of {"id": str, "label": 0|1, "prob": float} entries."""
    raw = (text or "").strip()
    m = _JSON_ARR_RE.search(raw)
    if not m:
        raise ValueError(f"no JSON array in LLM response: {raw[:120]!r}")
    arr = json.loads(m.group(0))
    if not isinstance(arr, list):
        raise ValueError("LLM batch response is not a JSON list")
    out: Dict[str, Tuple[int, float]] = {}
    for item in arr:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        sid = str(item["id"])
        lbl = int(item.get("label", 1 if float(item.get("prob", 0.5)) >= 0.5 else 0))
        if lbl not in (0, 1):
            continue
        raw_p = item.get("prob")
        prob = max(0.0, min(1.0, float(raw_p))) if isinstance(raw_p, (int, float)) and math.isfinite(raw_p) else (0.95 if lbl == 1 else 0.05)
        out[sid] = (lbl, prob)
    return out


def build_user_prompt(sample: SemanticSample) -> str:
    parts = [f"Language: {sample.lang}"]
    if sample.agent_text.strip():
        parts.append(f"Assistant: {sample.agent_text.strip()}")
    parts.append(f"User: {sample.user_text.strip()}")
    if sample.task == "bc" and isinstance(sample.meta.get("speech_ms"), (int, float)):
        parts.append(f"OverlapDurationMs: {int(sample.meta['speech_ms'])}")
    return "\n".join(parts)


def parse_logprobs_prob(resp: Dict[str, Any]) -> Optional[float]:
    """Extract normalized P(1) from OpenAI chat.completions first-token top_logprobs."""
    choices = resp.get("choices") or []
    if not choices:
        return None
    logprobs = choices[0].get("logprobs")
    if not isinstance(logprobs, dict):
        return None
    content = logprobs.get("content") or []
    if not content or not isinstance(content[0], dict):
        return None
    top = content[0].get("top_logprobs") or []
    lp_one: Optional[float] = None
    lp_zero: Optional[float] = None
    for entry in top:
        tok = str(entry.get("token") or "").strip().lower()
        lp = entry.get("logprob")
        if not isinstance(lp, (int, float)) or not math.isfinite(lp):
            continue
        if tok in ("1", "y", "yes", "true") and (lp_one is None or lp > lp_one):
            lp_one = float(lp)
        elif tok in ("0", "n", "no", "false") and (lp_zero is None or lp > lp_zero):
            lp_zero = float(lp)
    if lp_one is None and lp_zero is None:
        return None
    if lp_one is None:
        return max(0.0, min(1.0, 1.0 - math.exp(lp_zero)))  # type: ignore[arg-type]
    if lp_zero is None:
        return max(0.0, min(1.0, math.exp(lp_one)))
    m = max(lp_one, lp_zero)
    e1 = math.exp(lp_one - m)
    e0 = math.exp(lp_zero - m)
    return max(0.0, min(1.0, e1 / (e1 + e0)))


def parse_json_label(text: str) -> Tuple[int, float]:
    """Parse {"label": 0|1, "prob": float} from an LLM completion."""
    raw = (text or "").strip()
    m = _JSON_OBJ_RE.search(raw)
    if not m:
        if raw in ("0", "1"):
            val = int(raw)
            return val, 0.95 if val == 1 else 0.05
        raise ValueError(f"no JSON object in LLM response: {raw!r}")
    obj = json.loads(m.group(0))
    label = int(obj["label"])
    if label not in (0, 1):
        raise ValueError(f"invalid label {label!r}")
    raw_prob = obj.get("prob")
    if isinstance(raw_prob, (int, float)) and math.isfinite(raw_prob):
        prob = max(0.0, min(1.0, float(raw_prob)))
    else:
        prob = 0.95 if label == 1 else 0.05
    return label, prob


def default_http_post(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout_s: float) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


class LLMAPILabeler:
    """Thread-safe OpenAI-compatible LLM API labeler with logprobs->JSON and batch-JSON modes."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        mode: str = "auto",
        timeout_s: float = 30.0,
        max_retries: int = 3,
        max_tokens: int = 4096,
        preserve_label: bool = False,
        http_post: Optional[Callable[[str, Dict[str, str], Dict[str, Any], float], Dict[str, Any]]] = None,
    ) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.mode = mode
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.max_tokens = max_tokens
        self.preserve_label = preserve_label
        self._post = http_post or default_http_post

    def _headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _call_with_retry(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                return self._post(self.url, self._headers(), payload, self.timeout_s)
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code not in (408, 429, 500, 502, 503, 504):
                    raise
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_exc = exc
            time.sleep(min(8.0, 0.5 * (2**attempt)))
        assert last_exc is not None
        raise last_exc

    def _wrap_result(self, sample: SemanticSample, llm_label: int, prob: float, mode_tag: str) -> SemanticSample:
        final_label = sample.label if (self.preserve_label and sample.label is not None) else llm_label
        return SemanticSample(
            id=sample.id,
            task=sample.task,
            agent_text=sample.agent_text,
            user_text=sample.user_text,
            lang=sample.lang,
            label=final_label,
            soft_prob=prob,
            source=sample.source,
            split=sample.split,
            meta={
                **sample.meta,
                "labeler_model": self.model,
                "labeler_mode": mode_tag,
                "llm_label": llm_label,
            },
        )

    def label_batch(self, batch: Sequence[SemanticSample]) -> List[SemanticSample]:
        """Score a batch of samples in one completion call (ideal for reasoning/thinking models)."""
        compact = [
            {
                "id": s.id,
                "task": s.task,
                "lang": s.lang,
                "agent": s.agent_text[-120:],
                "user": s.user_text,
            }
            for s in batch
        ]
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": _BATCH_JSON_SYSTEM},
                {"role": "user", "content": json.dumps(compact, ensure_ascii=False)},
            ],
        }
        resp = self._call_with_retry(payload)
        choices = resp.get("choices") or []
        content = str(((choices[0].get("message") or {}).get("content")) if choices else "")
        parsed = parse_batch_json_labels(content)
        out: List[SemanticSample] = []
        for s in batch:
            hit = parsed.get(s.id)
            if hit is not None:
                out.append(self._wrap_result(s, hit[0], hit[1], "batch_json"))
        return out

    def label_sample(self, sample: SemanticSample) -> SemanticSample:
        user_msg = build_user_prompt(sample)
        if self.mode in ("auto", "logprobs"):
            sys_msg = _EOU_LOGPROBS_SYSTEM if sample.task == "eou" else _BC_LOGPROBS_SYSTEM
            payload = {
                "model": self.model,
                "temperature": 0.0,
                "max_tokens": 1,
                "logprobs": True,
                "top_logprobs": 5,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                ],
            }
            try:
                resp = self._call_with_retry(payload)
                prob = parse_logprobs_prob(resp)
                if prob is not None:
                    return self._wrap_result(sample, 1 if prob >= 0.5 else 0, prob, "logprobs")
                if self.mode == "logprobs":
                    raise ValueError("provider returned no usable logprobs")
            except urllib.error.HTTPError as exc:
                if self.mode == "logprobs" or exc.code not in (400, 422):
                    raise

        sys_msg = _EOU_JSON_SYSTEM if sample.task == "eou" else _BC_JSON_SYSTEM
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": max(48, self.max_tokens),
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
        }
        resp = self._call_with_retry(payload)
        choices = resp.get("choices") or []
        content = str(((choices[0].get("message") or {}).get("content")) if choices else "")
        label, prob = parse_json_label(content)
        return self._wrap_result(sample, label, prob, "json")


def load_existing_ids(path: str) -> Set[str]:
    if not os.path.isfile(path):
        return set()
    return {s.id for s in read_jsonl(path)}


def run_batch_labeling(
    in_path: str,
    out_path: str,
    labeler: LLMAPILabeler,
    concurrency: int = 8,
    resume: bool = True,
    limit: int = 0,
    batch_size: int = 1,
) -> Tuple[int, int, int]:
    """Label pending JSONL records concurrently, appending results incrementally."""
    done_ids = load_existing_ids(out_path) if resume else set()
    pending: List[SemanticSample] = []
    skipped = 0
    for s in read_jsonl(in_path):
        if s.id in done_ids:
            skipped += 1
            continue
        pending.append(s)
        if limit > 0 and len(pending) >= limit:
            break

    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    mode = "a" if (resume and os.path.isfile(out_path)) else "w"
    write_lock = threading.Lock()
    labeled = 0
    failed = 0

    use_batch = labeler.mode == "batch-json" or batch_size > 1
    with open(out_path, mode, encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            if use_batch:
                chunks = [pending[i : i + max(1, batch_size)] for i in range(0, len(pending), max(1, batch_size))]
                futs = {pool.submit(labeler.label_batch, ch): ch for ch in chunks}
                for fut in as_completed(futs):
                    ch = futs[fut]
                    try:
                        results = fut.result()
                    except Exception as exc:
                        failed += len(ch)
                        sys.stderr.write(f"[label_llm_api] batch failed ({len(ch)} items): {exc}\n")
                        continue
                    with write_lock:
                        for res in results:
                            fout.write(json.dumps(res.to_dict(), ensure_ascii=False) + "\n")
                        fout.flush()
                    labeled += len(results)
                    failed += max(0, len(ch) - len(results))
            else:
                futs = {pool.submit(labeler.label_sample, s): s for s in pending}
                for fut in as_completed(futs):
                    try:
                        res = fut.result()
                    except Exception as exc:
                        failed += 1
                        sys.stderr.write(f"[label_llm_api] failed id={futs[fut].id}: {exc}\n")
                        continue
                    with write_lock:
                        fout.write(json.dumps(res.to_dict(), ensure_ascii=False) + "\n")
                        fout.flush()
                    labeled += 1
    return labeled, skipped, failed


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Offline OpenAI-compatible LLM API labeler for Phase 6.")
    ap.add_argument("--in", dest="in_path", required=True, help="Input JSONL file")
    ap.add_argument("--out", required=True, help="Output labeled JSONL file")
    ap.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        help="OpenAI-compatible base URL (default: $OPENAI_BASE_URL)",
    )
    ap.add_argument(
        "--model",
        default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        help="Model name (default: $OPENAI_MODEL)",
    )
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding the API key")
    ap.add_argument("--mode", choices=("auto", "logprobs", "json", "batch-json"), default="auto", help="Scoring mode")
    ap.add_argument("--batch-size", type=int, default=1, help="Items per API request when using batch-json mode")
    ap.add_argument("--max-tokens", type=int, default=4096, help="Max completion tokens (set >= 2048 for thinking models)")
    ap.add_argument("--preserve-label", action="store_true", help="Keep original gold label and attach soft_prob + meta.llm_label")
    ap.add_argument("--concurrency", type=int, default=8, help="Max concurrent API requests")
    ap.add_argument("--timeout", type=float, default=90.0, help="Per-request HTTP timeout in seconds")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on records to label in this run")
    ap.add_argument("--no-resume", action="store_true", help="Overwrite --out instead of skipping existing IDs")
    args = ap.parse_args(argv)

    api_key = os.environ.get(args.api_key_env, "").strip()
    labeler = LLMAPILabeler(
        base_url=args.base_url,
        model=args.model,
        api_key=api_key,
        mode=args.mode,
        timeout_s=args.timeout,
        max_tokens=args.max_tokens,
        preserve_label=args.preserve_label,
    )
    labeled, skipped, failed = run_batch_labeling(
        in_path=args.in_path,
        out_path=args.out,
        labeler=labeler,
        concurrency=args.concurrency,
        resume=not args.no_resume,
        limit=args.limit,
        batch_size=args.batch_size,
    )
    print(f"labeled={labeled} skipped={skipped} failed={failed} -> {args.out}")
    return 1 if (failed > 0 and labeled == 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
