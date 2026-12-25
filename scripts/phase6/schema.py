#!/usr/bin/env python3
"""Canonical JSONL schema, normalization, and anti-leakage utilities for Phase 6.

Both EOU (turn-completion) and Backchannel (interruption vs continuer) tasks
share a single flat JSONL record layout so dataset mixing, LLM API labeling,
and dual-head encoder training consume the exact same contract.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
import re
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set
import unicodedata


VALID_TASKS = ("eou", "bc")
VALID_SPLITS = ("train", "val", "test", "unassigned")
_EOU_PUNCT_RE = re.compile(r"[.,!?;:。，！？；：、…~～\"'()（）]+")


def normalize_eou_text(text: str) -> str:
    """Apply identical NFKC + lowercase + punctuation-strip normalization used at serve time."""
    s = unicodedata.normalize("NFKC", text or "").strip().lower()
    s = _EOU_PUNCT_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def make_sample_id(task: str, agent_text: str, user_text: str, lang: str) -> str:
    """Compute a deterministic 16-hex-char sample ID for deduplication and resume."""
    payload = f"{task}\x1f{lang.lower()}\x1f{agent_text.strip()}\x1f{user_text.strip()}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


@dataclass
class SemanticSample:
    """Single EOU or Backchannel training/labeling example."""

    task: str
    agent_text: str
    user_text: str
    lang: str
    label: Optional[int] = None
    soft_prob: Optional[float] = None
    source: str = "custom"
    split: str = "train"
    id: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.task not in VALID_TASKS:
            raise ValueError(f"invalid task {self.task!r}; expected one of {VALID_TASKS}")
        if self.split not in VALID_SPLITS:
            raise ValueError(f"invalid split {self.split!r}; expected one of {VALID_SPLITS}")
        if self.label is not None and self.label not in (0, 1):
            raise ValueError(f"invalid label {self.label!r}; expected 0, 1, or None")
        if self.soft_prob is not None:
            p = float(self.soft_prob)
            if not (0.0 <= p <= 1.0):
                raise ValueError(f"soft_prob out of [0, 1]: {self.soft_prob!r}")
            self.soft_prob = round(p, 6)
        if not self.id:
            self.id = make_sample_id(self.task, self.agent_text, self.user_text, self.lang)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "SemanticSample":
        return cls(
            id=str(raw.get("id") or ""),
            task=str(raw["task"]),
            agent_text=str(raw.get("agent_text") or ""),
            user_text=str(raw.get("user_text") or ""),
            lang=str(raw.get("lang") or "multi"),
            label=None if raw.get("label") is None else int(raw["label"]),
            soft_prob=None if raw.get("soft_prob") is None else float(raw["soft_prob"]),
            source=str(raw.get("source") or "custom"),
            split=str(raw.get("split") or "train"),
            meta=dict(raw.get("meta") or {}),
        )


def read_jsonl(path: str) -> Iterator[SemanticSample]:
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            yield SemanticSample.from_dict(obj)


def write_jsonl(path: str, samples: Iterable[SemanticSample], append: bool = False) -> int:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    mode = "a" if append else "w"
    count = 0
    with open(path, mode, encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


DEFAULT_EVAL_BENCH_DIRS = (
    "eval/datasets/eot-bench",
    "eval/datasets/sid-bench",
    "eval/datasets/ten-turn",
    "eval/datasets/semantic-turn-taking",
)

_BREAK_TAG_RE = re.compile(r"<\s*break\s*>", re.IGNORECASE)


def _add_forbidden_text(val: Any, out: Set[str]) -> None:
    if not isinstance(val, str):
        return
    cleaned = _BREAK_TAG_RE.sub(" ", val)
    norm = normalize_eou_text(cleaned)
    if norm:
        out.add(norm)


def _extract_conversation_user_turns(conv: Any, out: Set[str]) -> None:
    if not isinstance(conv, str):
        return
    for line in conv.splitlines():
        s = line.strip()
        if s.lower().startswith("user:"):
            _add_forbidden_text(s[5:].strip(), out)


def _extract_texts_from_annotation(obj: Any, out: Set[str]) -> None:
    if isinstance(obj, dict):
        for key in ("text", "transcript", "user_text", "utterance", "text_with_break"):
            _add_forbidden_text(obj.get(key), out)
        if "conversation" in obj:
            _extract_conversation_user_turns(obj.get("conversation"), out)
        for v in obj.values():
            if isinstance(v, (dict, list)):
                _extract_texts_from_annotation(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _extract_texts_from_annotation(item, out)


def _read_parquet_dicts(path: str) -> Optional[List[Dict[str, Any]]]:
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


def _load_forbidden_file(path: str, out: Set[str]) -> None:
    if path.endswith(".json"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                _extract_texts_from_annotation(json.load(f), out)
        except (OSError, json.JSONDecodeError):
            return
    elif path.endswith(".jsonl"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        _extract_texts_from_annotation(json.loads(s), out)
                    except json.JSONDecodeError:
                        continue
        except OSError:
            return
    elif path.endswith(".parquet"):
        rows = _read_parquet_dicts(path)
        if rows:
            for row in rows:
                _extract_texts_from_annotation(row, out)
    elif path.endswith(".txt"):
        base = os.path.basename(path).lower()
        if base in ("license.txt", "readme.txt", "requirements.txt"):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    _add_forbidden_text(line, out)
        except OSError:
            return


def load_forbidden_texts(paths: Iterable[str]) -> Set[str]:
    """Load normalized utterances from held-out eval manifests/directories
    (eot-bench, sid-bench, ten-turn, semantic-turn-taking)."""
    forbidden: Set[str] = set()
    for p in paths:
        if not p or not os.path.exists(p):
            continue
        if os.path.isdir(p):
            for root, dirs, files in os.walk(p):
                dirs[:] = [d for d in dirs if d != ".git"]
                for fn in files:
                    if fn.endswith((".json", ".jsonl", ".txt", ".parquet")):
                        _load_forbidden_file(os.path.join(root, fn), forbidden)
        elif os.path.isfile(p):
            _load_forbidden_file(p, forbidden)
    return forbidden


def _is_short_universal_bc(sample: SemanticSample, norm: str) -> bool:
    return sample.task == "bc" and len(norm) <= 12 and len(norm.split()) <= 2


def filter_leakage(
    samples: Iterable[SemanticSample],
    forbidden: Set[str],
) -> tuple[List[SemanticSample], int]:
    """Drop any sample whose normalized user_text matches a held-out evaluation utterance.

    For 1-2 word universal backchannel tokens (e.g. 'yeah', 'uh-huh', '嗯'), single-string
    banning would wipe out the entire positive class across unrelated dialogue contexts, so
    those are exempted while all EOU utterances and substantive BC turns remain strictly guarded.
    """
    if not forbidden:
        kept = list(samples)
        return kept, 0
    kept: List[SemanticSample] = []
    dropped = 0
    for s in samples:
        norm = normalize_eou_text(s.user_text)
        if norm in forbidden and not _is_short_universal_bc(s, norm):
            dropped += 1
            continue
        kept.append(s)
    return kept, dropped
