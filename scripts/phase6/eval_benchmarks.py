#!/usr/bin/env python3
"""Unified 4-benchmark semantic evaluation runner for Phase 6.

Evaluates EOU and Backchannel models across all four held-out benchmarks under
`eval/datasets/` using the exact serve-time adapters from `inference-worker/server.py`:
  1. `eot-bench`            -> EOU (`pause`=0 vs `eot`=1) across EN & ZH
  2. `ten-turn`             -> EOU (`finished`=1 vs `unfinished`=0) + BC (`wait`=0 interruption recall)
  3. `sid-bench`            -> BC (`total_nonbreak=True`=1 vs `False`=0) across EN & ZH
  4. `semantic-turn-taking` -> EOU (`start_speaking`=1 vs `continue_listening`=0) &
                               BC (`continue_speaking`=1 vs `start_listening`=0) across TEN/SwDA/Synthetic

Supports `--backend unified-onnx` (Phase 6 dual-head model), `--backend legacy-onnx`
(LiveKit 0.5B Text EOU + optional BC ONNX), and `--backend heuristic` (zero-weight dry run).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
import re
import resource
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
WORKER_DIR = os.path.join(REPO_ROOT, "inference-worker")
_BREAK_TAG_RE = re.compile(r"<\s*break\s*>", re.IGNORECASE)


@dataclass(frozen=True)
class EvalItem:
    benchmark: str
    subset: str
    task: str  # "eou" or "bc"
    lang: str
    agent_text: str
    user_text: str
    label: int  # EOU: 1=complete, 0=incomplete; BC: 1=backchannel, 0=interruption
    speech_ms: int = 350


def load_eot_bench(bench_dir: str) -> List[EvalItem]:
    """Load pause (0) and eot (1) spans from `eval/datasets/eot-bench/*.json`."""
    if not bench_dir or not os.path.isdir(bench_dir):
        return []
    items: List[EvalItem] = []
    for fn in sorted(os.listdir(bench_dir)):
        if not fn.endswith(".json") or fn == "manifest.json":
            continue
        path = os.path.join(bench_dir, fn)
        try:
            with open(path, "r", encoding="utf-8") as f:
                obj = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        lang = str(obj.get("lang") or "en-US")
        base_lang = lang.split("-")[0].lower()
        for span in obj.get("spans") or []:
            stype = str(span.get("type") or "").lower()
            text = str(span.get("text") or "").strip()
            if not text or stype not in ("pause", "eot"):
                continue
            items.append(
                EvalItem(
                    benchmark="eot-bench",
                    subset=base_lang,
                    task="eou",
                    lang=lang,
                    agent_text="",
                    user_text=text,
                    label=1 if stype == "eot" else 0,
                )
            )
    return items


def load_ten_turn(bench_dir: str) -> List[EvalItem]:
    """Load TEN-Turn-TestSet `finished.txt` (EOU=1), `unfinished.txt` (EOU=0), and `wait.txt` (BC=0)."""
    if not bench_dir or not os.path.isdir(bench_dir):
        return []
    test_dir = os.path.join(bench_dir, "repo", "TEN-Turn-TestSet")
    if not os.path.isdir(test_dir):
        test_dir = bench_dir
    items: List[EvalItem] = []
    specs = (
        ("finished.txt", "eou", 1, "eou"),
        ("unfinished.txt", "eou", 0, "eou"),
        ("wait.txt", "bc", 0, "wait_interrupt"),
    )
    for fn, task, label, subset in specs:
        path = os.path.join(test_dir, fn)
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                text = line.strip()
                if not text:
                    continue
                items.append(
                    EvalItem(
                        benchmark="ten-turn",
                        subset=subset,
                        task=task,
                        lang="zh-CN",
                        agent_text="好的，我继续为您介绍接下来的步骤和注意事项。" if task == "bc" else "",
                        user_text=text,
                        label=label,
                    )
                )
    return items


def load_sid_bench(bench_dir: str) -> List[EvalItem]:
    """Load SID-Bench EN/ZH backchannel (`total_nonbreak=True`->1) vs interruption (`False`->0)."""
    if not bench_dir or not os.path.isdir(bench_dir):
        return []
    wav_dir = os.path.join(bench_dir, "repo", "test_wavs")
    if not os.path.isdir(wav_dir):
        wav_dir = bench_dir
    items: List[EvalItem] = []
    for fn, lang, subset in (
        ("en_test_lines.jsonl", "en-US", "en"),
        ("zh_test_lines.jsonl", "zh-CN", "zh"),
    ):
        path = os.path.join(wav_dir, fn)
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                obj = json.loads(raw)
                text_raw = obj.get("text_with_break")
                if not isinstance(text_raw, str):
                    continue
                text = re.sub(r"\s+", " ", _BREAK_TAG_RE.sub(" ", text_raw)).strip()
                if not text:
                    continue
                is_bc = bool(obj.get("total_nonbreak"))
                dur_ms = int(float(obj.get("duration") or 0.4) * 1000)
                items.append(
                    EvalItem(
                        benchmark="sid-bench",
                        subset=subset,
                        task="bc",
                        lang=lang,
                        agent_text="",
                        user_text=text,
                        label=1 if is_bc else 0,
                        speech_ms=max(150, min(dur_ms, 1200)),
                    )
                )
    return items


def _parse_stt_conversation(conv: str) -> Tuple[str, str]:
    """Split multi-line `User: .../Agent: ...` transcript into `(last_agent, last_user)`."""
    last_agent = ""
    last_user = ""
    for line in (conv or "").splitlines():
        s = line.strip()
        if not s:
            continue
        low = s.lower()
        if low.startswith("agent:"):
            last_agent = s[6:].strip()
        elif low.startswith("user:"):
            last_user = s[5:].strip()
    return last_agent, last_user


def _read_parquet_rows(path: str) -> Optional[List[Dict[str, Any]]]:
    try:
        import pyarrow.parquet as pq  # type: ignore

        return pq.read_table(path).to_pylist()
    except ImportError:
        pass
    try:
        import pandas as pd  # type: ignore

        return pd.read_parquet(path).to_dict(orient="records")
    except Exception:
        return None


# Action class IDs from anyreach-ai/semantic-turn-taking-benchmark README:
# 0=start_speaking (EOU=1), 1=continue_listening (EOU=0),
# 2=start_listening (BC=0), 3=continue_speaking (BC=1)
_STT_ACTION_MAP: Dict[Any, Tuple[str, int]] = {
    0: ("eou", 1),
    "start_speaking": ("eou", 1),
    1: ("eou", 0),
    "continue_listening": ("eou", 0),
    2: ("bc", 0),
    "start_listening": ("bc", 0),
    3: ("bc", 1),
    "continue_speaking": ("bc", 1),
}


def load_semantic_turn_taking(bench_dir: str) -> Tuple[List[EvalItem], Optional[str]]:
    """Load `semantic-turn-taking` parquet subsets (TEN, SwDA, Synthetic)."""
    if not bench_dir or not os.path.isdir(bench_dir):
        return [], "directory not found"
    data_dir = os.path.join(bench_dir, "repo", "data")
    if not os.path.isdir(data_dir):
        data_dir = bench_dir
    parquet_files = sorted(fn for fn in os.listdir(data_dir) if fn.endswith(".parquet"))
    if not parquet_files:
        return [], "no parquet files found"

    items: List[EvalItem] = []
    for fn in parquet_files:
        subset = fn.split("-")[0]
        rows = _read_parquet_rows(os.path.join(data_dir, fn))
        if rows is None:
            return [], "install pyarrow or pandas to read semantic-turn-taking parquet files"
        for row in rows:
            mapped = _STT_ACTION_MAP.get(row.get("action"))
            if mapped is None:
                continue
            task, label = mapped
            agent_text, user_text = _parse_stt_conversation(str(row.get("conversation") or ""))
            if not user_text:
                continue
            items.append(
                EvalItem(
                    benchmark="semantic-turn-taking",
                    subset=f"{subset}_{task}",
                    task=task,
                    lang="en-US",
                    agent_text=agent_text,
                    user_text=user_text,
                    label=label,
                )
            )
    return items, None


def compute_binary_metrics(preds: Sequence[int], labels: Sequence[int]) -> Dict[str, Any]:
    """Compute accuracy, precision, recall, F1, macro-F1, and negative-class recall."""
    tp = fp = fn = tn = 0
    for p, y in zip(preds, labels):
        if p == 1 and y == 1:
            tp += 1
        elif p == 1 and y == 0:
            fp += 1
        elif p == 0 and y == 1:
            fn += 1
        else:
            tn += 1
    n = len(labels)
    acc = (tp + tn) / max(n, 1)
    pos_prec = tp / max(tp + fp, 1)
    pos_rec = tp / max(tp + fn, 1)
    pos_f1 = (2.0 * pos_prec * pos_rec / (pos_prec + pos_rec)) if (pos_prec + pos_rec) > 0 else 0.0
    neg_prec = tn / max(tn + fn, 1)
    neg_rec = tn / max(tn + fp, 1)
    neg_f1 = (2.0 * neg_prec * neg_rec / (neg_prec + neg_rec)) if (neg_prec + neg_rec) > 0 else 0.0
    macro_f1 = 0.5 * (pos_f1 + neg_f1)
    return {
        "n": n,
        "pos_n": tp + fn,
        "neg_n": tn + fp,
        "acc": round(acc, 4),
        "pos_f1": round(pos_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "pos_recall": round(pos_rec, 4),
        "neg_recall": round(neg_rec, 4),
    }


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * max(0.0, min(100.0, pct)) / 100.0
    lo = int(math.floor(idx))
    hi = min(len(ordered) - 1, lo + 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def build_evaluator(
    backend: str,
    model_dir: str,
    text_eou_dir: str = "",
    bc_model_dir: str = "",
) -> Tuple[Callable[[EvalItem], int], str]:
    """Build a `(EvalItem) -> pred_label` callable reusing production worker adapters."""
    if WORKER_DIR not in sys.path:
        sys.path.insert(0, WORKER_DIR)
    import server as worker_server  # type: ignore

    if backend == "unified-onnx":
        adapter = worker_server.UnifiedSemanticONNXAdapter(model_dir)

        def _eval_unified(item: EvalItem) -> int:
            if item.task == "eou":
                p = adapter.predict_text(item.agent_text, item.user_text, item.lang)
                return 1 if p >= 0.5 else 0
            is_bc, _, _ = adapter.classify(item.user_text, item.speech_ms, [], item.lang, item.agent_text)
            return 1 if is_bc else 0

        return _eval_unified, f"unified-onnx:{adapter.version}"

    if backend == "legacy-onnx":
        text_pred = worker_server.TextEOUONNXPredictor(text_eou_dir) if text_eou_dir else worker_server.HeuristicPredictor()
        bc_clf = (
            worker_server.ONNXBackchannelClassifier(bc_model_dir)
            if bc_model_dir
            else worker_server.UniversalBackchannelClassifier()
        )

        def _eval_legacy(item: EvalItem) -> int:
            if item.task == "eou":
                if hasattr(text_pred, "predict_text"):
                    p = text_pred.predict_text(item.agent_text, item.user_text, item.lang)
                else:
                    _, _, p = text_pred.predict(b"", item.agent_text, item.user_text, item.lang)
                return 1 if p >= 0.5 else 0
            is_bc, _, _ = bc_clf.classify(item.user_text, item.speech_ms, [], item.lang, item.agent_text)
            return 1 if is_bc else 0

        return _eval_legacy, f"legacy:{text_pred.version}+{bc_clf.version}"

    heur_eou = worker_server.HeuristicPredictor()
    heur_bc = worker_server.UniversalBackchannelClassifier()

    def _eval_heur(item: EvalItem) -> int:
        if item.task == "eou":
            _, _, p = heur_eou.predict(b"", item.agent_text, item.user_text, item.lang)
            return 1 if p >= 0.5 else 0
        is_bc, _, _ = heur_bc.classify(item.user_text, item.speech_ms, [], item.lang, item.agent_text)
        return 1 if is_bc else 0

    return _eval_heur, f"heuristic:{heur_eou.version}+{heur_bc.version}"


def evaluate_items(
    items: Sequence[EvalItem],
    predict_fn: Callable[[EvalItem], int],
    max_per_subset: int = 0,
) -> Dict[str, Any]:
    """Run predictions grouped by (benchmark, subset, task) and aggregate metrics + latency."""
    groups: Dict[Tuple[str, str, str], List[EvalItem]] = {}
    for item in items:
        groups.setdefault((item.benchmark, item.subset, item.task), []).append(item)

    results: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []
    for (bench, subset, task), group in sorted(groups.items()):
        slice_items = group[:max_per_subset] if max_per_subset > 0 else group
        preds: List[int] = []
        labels: List[int] = []
        for item in slice_items:
            t0 = time.perf_counter()
            preds.append(int(predict_fn(item)))
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            labels.append(item.label)
        metrics = compute_binary_metrics(preds, labels)
        results.append({"benchmark": bench, "subset": subset, "task": task, **metrics})

    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports kilobytes.
    peak_rss_mb = rss_raw / (1024.0 * 1024.0) if sys.platform == "darwin" else rss_raw / 1024.0
    return {
        "rows": results,
        "latency_p50_ms": round(_percentile(latencies_ms, 50.0), 2),
        "latency_p95_ms": round(_percentile(latencies_ms, 95.0), 2),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "total_eval_items": len(latencies_ms),
    }


def render_markdown_table(report: Dict[str, Any]) -> str:
    lines = [
        f"| Benchmark | Subset | Task | N | Acc | Macro-F1 | Pos-Rec | Neg-Rec (Hold/Int) |",
        f"| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report["rows"]:
        lines.append(
            f"| {r['benchmark']} | {r['subset']} | {r['task']} | {r['n']} | "
            f"{r['acc']:.4f} | {r['macro_f1']:.4f} | {r['pos_recall']:.4f} | {r['neg_recall']:.4f} |"
        )
    lines.append("")
    lines.append(
        f"Latency P50={report['latency_p50_ms']}ms, P95={report['latency_p95_ms']}ms, "
        f"Peak RSS={report['peak_rss_mb']}MB, Total={report['total_eval_items']} items"
    )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run unified 4-benchmark Phase 6 evaluation.")
    ap.add_argument("--backend", choices=("unified-onnx", "legacy-onnx", "heuristic"), default="unified-onnx")
    ap.add_argument("--model-dir", default="models/unified-semantic", help="UNIFIED_SEMANTIC_MODEL_DIR for unified-onnx")
    ap.add_argument("--text-eou-dir", default="", help="TEXT_EOU_MODEL_DIR for legacy-onnx")
    ap.add_argument("--bc-model-dir", default="", help="BACKCHANNEL_MODEL_DIR for legacy-onnx")
    ap.add_argument("--datasets-root", default="eval/datasets", help="Root containing the 4 benchmark directories")
    ap.add_argument("--max-per-subset", type=int, default=0, help="Optional cap per subset for quick smoke checks")
    ap.add_argument("--out-json", default="", help="Optional path to write full JSON evaluation report")
    args = ap.parse_args(argv)

    all_items: List[EvalItem] = []
    notes: Dict[str, str] = {}
    all_items.extend(load_eot_bench(os.path.join(args.datasets_root, "eot-bench")))
    all_items.extend(load_ten_turn(os.path.join(args.datasets_root, "ten-turn")))
    all_items.extend(load_sid_bench(os.path.join(args.datasets_root, "sid-bench")))
    stt_items, stt_note = load_semantic_turn_taking(os.path.join(args.datasets_root, "semantic-turn-taking"))
    all_items.extend(stt_items)
    if stt_note:
        notes["semantic-turn-taking"] = stt_note

    predict_fn, backend_label = build_evaluator(
        args.backend,
        model_dir=args.model_dir,
        text_eou_dir=args.text_eou_dir,
        bc_model_dir=args.bc_model_dir,
    )
    report = evaluate_items(all_items, predict_fn, max_per_subset=args.max_per_subset)
    report["backend"] = backend_label
    if notes:
        report["notes"] = notes

    print(f"# Phase 6 4-Benchmark Evaluation ({backend_label})\n")
    print(render_markdown_table(report))
    if notes:
        print("\nNotes:", json.dumps(notes, ensure_ascii=False))

    if args.out_json:
        parent = os.path.dirname(os.path.abspath(args.out_json))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\nSaved JSON report -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
