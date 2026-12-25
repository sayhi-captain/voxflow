#!/usr/bin/env python3
"""Ingest open-source spoken/dialogue corpora into the canonical Phase 6 JSONL schema.

Supported local open-source corpora:
  1. Switchboard Dialog Act (SwDA, `swda.zip`):
     - Real English telephone conversations with native dialog-act tags.
     - Produces both `bc` (Backchannel `b` vs floor-taking interruptions/questions)
       and `eou` (complete statements/questions vs abandoned/interrupted `%` & prefixes).
  2. KdConv (`kdconv_repo/data/{film,music,travel}/train.json`):
     - Multi-domain Chinese multi-turn dialogues.
     - Produces Chinese `eou` complete turns and mid-utterance prefix cutoffs.

All samples pass through the unified held-out anti-leakage filter covering
`eval/datasets/eot-bench`, `eval/datasets/sid-bench`, and `eval/datasets/ten-turn`,
and are split by conversation ID so no dialogue leaks across train/val.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import os
import random
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple
import zipfile

try:
    from scripts.phase6.schema import (
        DEFAULT_EVAL_BENCH_DIRS,
        SemanticSample,
        filter_leakage,
        load_forbidden_texts,
        write_jsonl,
    )
except ImportError:  # pragma: no cover - direct script execution
    from schema import (  # type: ignore
        DEFAULT_EVAL_BENCH_DIRS,
        SemanticSample,
        filter_leakage,
        load_forbidden_texts,
        write_jsonl,
    )


_SWDA_NONVERBAL_RE = re.compile(r"<<[^>]*>>|<[^>]*>|\(\([^)]*\)\)|#")
_SWDA_DISFLUENCY_OPEN_RE = re.compile(r"\{[A-Z]\s+")
_SWDA_BRACKETS_RE = re.compile(r"[\[\]\{\}+/]|--")
_SWDA_SPACE_RE = re.compile(r"\s+")
_ZH_SENT_END_RE = re.compile(r"[。！？.!?…]+$")

_SWDA_COMPLETE_ACTS = frozenset({"sd", "sv", "qy", "qw", "qo", "ad", "aa", "ar", "no", "ng", "nd", "qy^d", "ny", "nn", "ft", "fc", "bk", "ba"})
_SWDA_INTERRUPT_ACTS = frozenset({"ar", "ng", "nd", "no", "qy", "qw", "qo", "ad", "sd", "sv"})


def clean_swda_text(raw: str) -> str:
    """Strip Switchboard markup (`{F uh}`, `[ a + b ]`, `<laughter>`, `/`, `--`) to plain spoken text."""
    s = _SWDA_NONVERBAL_RE.sub(" ", raw or "")
    s = _SWDA_DISFLUENCY_OPEN_RE.sub("", s)
    s = _SWDA_BRACKETS_RE.sub(" ", s)
    s = re.sub(r"\s+([,.?!'])", r"\1", s)
    s = _SWDA_SPACE_RE.sub(" ", s).strip()
    return s.strip("- ").strip()


def _base_act_tag(act_tag: str) -> str:
    tag = (act_tag or "").strip().split("^")[0].split(",")[0].split(";")[0]
    return tag.strip()


def _split_from_group(group_key: str, val_ratio: float) -> str:
    h = int(hashlib.sha256(group_key.encode("utf-8")).hexdigest()[:8], 16)
    return "val" if (h / 0xFFFFFFFF) < val_ratio else "train"


def _balanced_sample(pos: List[SemanticSample], neg: List[SemanticSample], limit: int, rng: random.Random) -> List[SemanticSample]:
    rng.shuffle(pos)
    rng.shuffle(neg)
    half = limit // 2
    take_pos = pos[:half]
    take_neg = neg[: limit - len(take_pos)]
    out = take_pos + take_neg
    rng.shuffle(out)
    return out


def _length_balanced_sample(
    pos: List[SemanticSample],
    neg: List[SemanticSample],
    limit: int,
    rng: random.Random,
    is_short_fn,
    short_ratio: float = 0.30,
) -> List[SemanticSample]:
    """Balance positives/negatives both globally and within the short-utterance bucket
    to prevent short-length shortcut bias (e.g. 'short text => incomplete')."""
    if limit <= 0:
        return []
    s_pos = [x for x in pos if is_short_fn(x)]
    l_pos = [x for x in pos if not is_short_fn(x)]
    s_neg = [x for x in neg if is_short_fn(x)]
    l_neg = [x for x in neg if not is_short_fn(x)]
    for bucket in (s_pos, l_pos, s_neg, l_neg):
        rng.shuffle(bucket)

    target_short_each = min(int(limit * short_ratio) // 2, len(s_pos), len(s_neg))
    take_pos = s_pos[:target_short_each]
    take_neg = s_neg[:target_short_each]

    rem_pos = (limit // 2) - len(take_pos)
    rem_neg = (limit - limit // 2) - len(take_neg)
    take_pos.extend(l_pos[:rem_pos])
    if len(take_pos) < limit // 2:
        take_pos.extend(s_pos[target_short_each : target_short_each + (limit // 2 - len(take_pos))])
    take_neg.extend(l_neg[:rem_neg])
    if len(take_neg) < (limit - len(take_pos)):
        need = limit - len(take_pos) - len(take_neg)
        take_neg.extend(s_neg[target_short_each : target_short_each + need])

    out = take_pos + take_neg
    rng.shuffle(out)
    return out


def _make_en_prefix(text: str, rng: random.Random) -> Optional[str]:
    words = text.split()
    if len(words) < 3:
        return None
    if len(words) == 3:
        cut = rng.randint(1, 2)
    else:
        lo = 1 if rng.random() < 0.25 else 2
        cut = rng.randint(lo, max(lo, len(words) - 2))
    prefix = " ".join(words[:cut]).rstrip(".,!?;:")
    return prefix if len(prefix.split()) >= 1 else None


def extract_swda_samples(
    swda_zip_path: str,
    max_bc: int = 8000,
    max_eou: int = 8000,
    seed: int = 42,
) -> List[SemanticSample]:
    """Extract English Backchannel (`bc`) and EOU (`eou`) samples from Switchboard Dialog Act `swda.zip`."""
    if not swda_zip_path or not os.path.isfile(swda_zip_path):
        return []
    rng = random.Random(seed)
    bc_pos: List[SemanticSample] = []
    bc_neg: List[SemanticSample] = []
    eou_pos: List[SemanticSample] = []
    eou_neg: List[SemanticSample] = []

    with zipfile.ZipFile(swda_zip_path, "r") as zf:
        csv_names = sorted(n for n in zf.namelist() if n.endswith(".utt.csv"))
        for name in csv_names:
            conv_id = f"swda:{os.path.basename(name).split('.')[0]}"
            last_by_caller: Dict[str, str] = {}
            with zf.open(name, "r") as raw_f:
                reader = csv.DictReader(io.TextIOWrapper(raw_f, encoding="utf-8", errors="replace"))
                for row in reader:
                    caller = (row.get("caller") or "").strip().lstrip("@")
                    act = _base_act_tag(row.get("act_tag") or "")
                    text = clean_swda_text(row.get("text") or "")
                    if not caller or not text:
                        continue
                    other = "B" if caller == "A" else "A"
                    agent_text = last_by_caller.get(other, "")
                    words = text.split()
                    n_words = len(words)

                    if act == "b" and 1 <= n_words <= 5:
                        bc_pos.append(
                            SemanticSample(
                                task="bc",
                                agent_text=agent_text,
                                user_text=text,
                                lang="en-US",
                                label=1,
                                source="swda_bc",
                                meta={"conv_id": conv_id, "act_tag": act},
                            )
                        )
                    elif act in _SWDA_INTERRUPT_ACTS and 1 <= n_words <= 10 and agent_text:
                        bc_neg.append(
                            SemanticSample(
                                task="bc",
                                agent_text=agent_text,
                                user_text=text,
                                lang="en-US",
                                label=0,
                                source="swda_interrupt",
                                meta={"conv_id": conv_id, "act_tag": act},
                            )
                        )

                    if act == "%" and 1 <= n_words <= 14:
                        eou_neg.append(
                            SemanticSample(
                                task="eou",
                                agent_text=agent_text,
                                user_text=text.rstrip(".?!"),
                                lang="en-US",
                                label=0,
                                source="swda_abandoned",
                                meta={"conv_id": conv_id, "act_tag": act},
                            )
                        )
                    elif act in _SWDA_COMPLETE_ACTS and 1 <= n_words <= 24:
                        eou_pos.append(
                            SemanticSample(
                                task="eou",
                                agent_text=agent_text,
                                user_text=text,
                                lang="en-US",
                                label=1,
                                source="swda_complete",
                                meta={"conv_id": conv_id, "act_tag": act},
                            )
                        )
                        prefix = _make_en_prefix(text, rng)
                        if prefix and rng.random() < 0.35:
                            eou_neg.append(
                                SemanticSample(
                                    task="eou",
                                    agent_text=agent_text,
                                    user_text=prefix,
                                    lang="en-US",
                                    label=0,
                                    source="swda_prefix",
                                    meta={"conv_id": conv_id, "act_tag": act},
                                )
                            )

                    last_by_caller[caller] = text

    return _balanced_sample(bc_pos, bc_neg, max_bc, rng) + _length_balanced_sample(
        eou_pos,
        eou_neg,
        max_eou,
        rng,
        is_short_fn=lambda s: len(s.user_text.split()) <= 3,
        short_ratio=0.35,
    )


def _make_zh_prefix(text: str, rng: random.Random) -> Optional[str]:
    clean = text.strip()
    if len(clean) < 6:
        return None
    lo = max(2, int(len(clean) * 0.30))
    hi = max(lo, int(len(clean) * 0.72))
    cut = rng.randint(lo, hi)
    prefix = _ZH_SENT_END_RE.sub("", clean[:cut]).rstrip("，,、；;：:")
    return prefix if len(prefix) >= 2 else None


def extract_kdconv_samples(
    kdconv_data_dir: str,
    max_eou: int = 8000,
    seed: int = 42,
) -> List[SemanticSample]:
    """Extract Chinese multi-turn EOU complete/incomplete samples from KdConv."""
    if not kdconv_data_dir or not os.path.isdir(kdconv_data_dir):
        return []
    rng = random.Random(seed + 101)
    eou_pos: List[SemanticSample] = []
    eou_neg: List[SemanticSample] = []

    for domain in ("film", "music", "travel"):
        path = os.path.join(kdconv_data_dir, domain, "train.json")
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            dialogues = json.load(f)
        for idx, dlg in enumerate(dialogues):
            conv_id = f"kdconv:{domain}:{idx}"
            msgs = dlg.get("messages") or []
            prev_text = ""
            for msg in msgs:
                text = str(msg.get("message") or "").strip()
                if len(text) < 2:
                    prev_text = text or prev_text
                    continue
                eou_pos.append(
                    SemanticSample(
                        task="eou",
                        agent_text=prev_text,
                        user_text=text,
                        lang="zh-CN",
                        label=1,
                        source=f"kdconv_{domain}",
                        meta={"conv_id": conv_id},
                    )
                )
                prefix = _make_zh_prefix(text, rng)
                if prefix:
                    eou_neg.append(
                        SemanticSample(
                            task="eou",
                            agent_text=prev_text,
                            user_text=prefix,
                            lang="zh-CN",
                            label=0,
                            source=f"kdconv_{domain}_prefix",
                            meta={"conv_id": conv_id},
                        )
                    )
                prev_text = text

    return _length_balanced_sample(
        eou_pos,
        eou_neg,
        max_eou,
        rng,
        is_short_fn=lambda s: len(s.user_text.strip()) <= 4,
        short_ratio=0.25,
    )


_RAMC_SPAN_RE = re.compile(r"^\[\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*\]$")
_RAMC_NOISE_RE = re.compile(r"\[[^\]]*\]|\*+")


def _clean_ramc_text(raw: str) -> str:
    s = _RAMC_NOISE_RE.sub("", raw or "").strip()
    return re.sub(r"\s+", " ", s).strip()


def _parse_ramc_transcript(path: str) -> List[Tuple[float, float, str, str]]:
    segs: List[Tuple[float, float, str, str]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 4:
                continue
            m = _RAMC_SPAN_RE.match(parts[0].strip())
            if not m:
                continue
            start, end = float(m.group(1)), float(m.group(2))
            spk = parts[1].strip()
            text = _clean_ramc_text(parts[3])
            if end > start and spk and text:
                segs.append((start, end, spk, text))
    segs.sort(key=lambda x: (x[0], x[1]))
    return segs


def extract_ramc_samples(
    ramc_txt_dir: str,
    max_bc: int = 8000,
    max_eou: int = 6000,
    seed: int = 42,
) -> List[SemanticSample]:
    """Extract real spoken Mandarin Backchannel/Interruption (`bc`) and EOU (`eou`)
    samples from MagicData-RAMC speaker-timestamped TXT files."""
    if not ramc_txt_dir or not os.path.isdir(ramc_txt_dir):
        return []
    rng = random.Random(seed + 202)
    bc_pos: List[SemanticSample] = []
    bc_neg: List[SemanticSample] = []
    eou_pos: List[SemanticSample] = []
    eou_neg: List[SemanticSample] = []

    txt_files: List[str] = []
    for root, _, files in os.walk(ramc_txt_dir):
        for fn in sorted(files):
            if fn.endswith(".txt") and not fn.lower().startswith(("readme", "spkinfo", "uttinfo")):
                txt_files.append(os.path.join(root, fn))

    for path in txt_files:
        conv_id = f"ramc:{os.path.splitext(os.path.basename(path))[0]}"
        segs = _parse_ramc_transcript(path)
        if len(segs) < 3:
            continue
        for i, (s_start, s_end, spk, text) in enumerate(segs):
            dur = s_end - s_start
            prev_other = next((segs[j] for j in range(i - 1, -1, -1) if segs[j][2] != spk), None)
            if prev_other is None:
                continue
            _, p_end, p_spk, p_text = prev_other
            next_seg = segs[i + 1] if i + 1 < len(segs) else None

            if s_start < p_end + 0.25:
                prev_continues = (p_end > s_end + 0.15) or (next_seg is not None and next_seg[2] == p_spk)
                curr_takes_floor = (not prev_continues) and (next_seg is None or next_seg[2] == spk or len(text) >= 4)
                if prev_continues and dur <= 1.25 and len(text) <= 6 and not text.endswith(("?", "？", "!", "！")):
                    bc_pos.append(
                        SemanticSample(
                            task="bc",
                            agent_text=p_text,
                            user_text=text,
                            lang="zh-CN",
                            label=1,
                            source="ramc_overlap_bc",
                            meta={"conv_id": conv_id, "speech_ms": int(dur * 1000)},
                        )
                    )
                elif curr_takes_floor and len(text) >= 2:
                    bc_neg.append(
                        SemanticSample(
                            task="bc",
                            agent_text=p_text,
                            user_text=text,
                            lang="zh-CN",
                            label=0,
                            source="ramc_overlap_interrupt",
                            meta={"conv_id": conv_id, "speech_ms": int(dur * 1000)},
                        )
                    )

            if next_seg is not None and len(text) >= 2:
                gap = next_seg[0] - s_end
                if next_seg[2] == spk and 0.15 <= gap <= 1.2:
                    eou_neg.append(
                        SemanticSample(
                            task="eou",
                            agent_text=p_text,
                            user_text=_ZH_SENT_END_RE.sub("", text),
                            lang="zh-CN",
                            label=0,
                            source="ramc_hold_pause",
                            meta={"conv_id": conv_id, "gap_ms": int(gap * 1000)},
                        )
                    )
                elif next_seg[2] != spk and gap >= -0.1:
                    eou_pos.append(
                        SemanticSample(
                            task="eou",
                            agent_text=p_text,
                            user_text=text,
                            lang="zh-CN",
                            label=1,
                            source="ramc_complete_turn",
                            meta={"conv_id": conv_id},
                        )
                    )

    return _balanced_sample(bc_pos, bc_neg, max_bc, rng) + _length_balanced_sample(
        eou_pos,
        eou_neg,
        max_eou,
        rng,
        is_short_fn=lambda s: len(s.user_text.strip()) <= 4,
        short_ratio=0.30,
    )


def _iter_crosswoz_dialogues(payload: Any) -> Iterable[Tuple[str, List[Tuple[str, str]]]]:
    """Yield `(dial_id, [(role, text), ...])` for both ConvLab-3 `dialogues.json` and legacy dict schemas."""
    if isinstance(payload, list):
        for idx, dial in enumerate(payload):
            if not isinstance(dial, dict):
                continue
            split = str(dial.get("data_split") or "").lower()
            if split == "test":
                continue
            dial_id = str(dial.get("dialogue_id") or idx)
            turns: List[Tuple[str, str]] = []
            for t in dial.get("turns") or []:
                role = str(t.get("speaker") or t.get("role") or "").lower()
                text = str(t.get("utterance") or t.get("content") or "").strip()
                turns.append((role, text))
            yield dial_id, turns
    elif isinstance(payload, dict):
        for dial_id, dial in payload.items():
            if not isinstance(dial, dict):
                continue
            turns = []
            for msg in dial.get("messages") or []:
                role = str(msg.get("role") or "").lower()
                text = str(msg.get("content") or "").strip()
                turns.append((role, text))
            yield str(dial_id), turns


def extract_crosswoz_samples(
    crosswoz_zip_path: str,
    max_eou: int = 6000,
    seed: int = 42,
) -> List[SemanticSample]:
    """Extract Chinese task-oriented multi-turn EOU samples from CrossWOZ `data.zip`."""
    if not crosswoz_zip_path or not os.path.isfile(crosswoz_zip_path) or not zipfile.is_zipfile(crosswoz_zip_path):
        return []
    rng = random.Random(seed + 303)
    eou_pos: List[SemanticSample] = []
    eou_neg: List[SemanticSample] = []

    with zipfile.ZipFile(crosswoz_zip_path, "r") as zf:
        target_files = [
            n
            for n in zf.namelist()
            if n.endswith("dialogues.json") or n.endswith("train.json") or n.endswith("val.json")
        ]
        for name in sorted(target_files):
            with zf.open(name, "r") as raw_f:
                payload = json.load(io.TextIOWrapper(raw_f, encoding="utf-8"))
            for dial_id, turns in _iter_crosswoz_dialogues(payload):
                conv_id = f"crosswoz:{dial_id}"
                prev_sys = ""
                for role, text in turns:
                    if role in ("sys", "system"):
                        prev_sys = text
                        continue
                    if role not in ("usr", "user") or len(text) < 2:
                        continue
                    eou_pos.append(
                        SemanticSample(
                            task="eou",
                            agent_text=prev_sys,
                            user_text=text,
                            lang="zh-CN",
                            label=1,
                            source="crosswoz_complete",
                            meta={"conv_id": conv_id},
                        )
                    )
                    prefix = _make_zh_prefix(text, rng)
                    if prefix:
                        eou_neg.append(
                            SemanticSample(
                                task="eou",
                                agent_text=prev_sys,
                                user_text=prefix,
                                lang="zh-CN",
                                label=0,
                                source="crosswoz_prefix",
                                meta={"conv_id": conv_id},
                            )
                        )

    return _length_balanced_sample(
        eou_pos,
        eou_neg,
        max_eou,
        rng,
        is_short_fn=lambda s: len(s.user_text.strip()) <= 4,
        short_ratio=0.25,
    )


def extract_sgd_multiwoz_samples(
    root_dir: str,
    source_prefix: str = "sgd",
    max_eou: int = 10000,
    seed: int = 42,
) -> List[SemanticSample]:
    """Extract English task-oriented virtual-assistant EOU samples from Google SGD
    or MultiWOZ 2.2 (`train/` and `dev/` `dialogues_*.json`)."""
    if not root_dir or not os.path.isdir(root_dir):
        return []
    rng = random.Random(seed + (404 if source_prefix == "sgd" else 505))
    eou_pos: List[SemanticSample] = []
    eou_neg: List[SemanticSample] = []

    json_files: List[str] = []
    for sub in ("train", "dev"):
        sub_dir = os.path.join(root_dir, sub)
        if not os.path.isdir(sub_dir):
            continue
        for fn in sorted(os.listdir(sub_dir)):
            if fn.startswith("dialogues_") and fn.endswith(".json"):
                json_files.append(os.path.join(sub_dir, fn))

    for path in json_files:
        with open(path, "r", encoding="utf-8") as f:
            dialogues = json.load(f)
        if not isinstance(dialogues, list):
            continue
        for idx, dial in enumerate(dialogues):
            if not isinstance(dial, dict):
                continue
            dial_id = str(dial.get("dialogue_id") or idx)
            conv_id = f"{source_prefix}:{dial_id}"
            prev_sys = ""
            for turn in dial.get("turns") or []:
                speaker = str(turn.get("speaker") or "").strip().upper()
                text = str(turn.get("utterance") or "").strip()
                if not text:
                    continue
                if speaker == "SYSTEM":
                    prev_sys = text
                    continue
                if speaker != "USER":
                    continue
                n_words = len(text.split())
                if not (1 <= n_words <= 32):
                    continue
                eou_pos.append(
                    SemanticSample(
                        task="eou",
                        agent_text=prev_sys,
                        user_text=text,
                        lang="en-US",
                        label=1,
                        source=f"{source_prefix}_complete",
                        meta={"conv_id": conv_id},
                    )
                )
                prefix = _make_en_prefix(text, rng)
                if prefix:
                    eou_neg.append(
                        SemanticSample(
                            task="eou",
                            agent_text=prev_sys,
                            user_text=prefix,
                            lang="en-US",
                            label=0,
                            source=f"{source_prefix}_prefix",
                            meta={"conv_id": conv_id},
                        )
                    )

    return _length_balanced_sample(
        eou_pos,
        eou_neg,
        max_eou,
        rng,
        is_short_fn=lambda s: len(s.user_text.split()) <= 3,
        short_ratio=0.35,
    )


def deduplicate_and_split(samples: Iterable[SemanticSample], val_ratio: float = 0.1) -> List[SemanticSample]:
    seen = set()
    out: List[SemanticSample] = []
    for s in samples:
        if s.id in seen:
            continue
        seen.add(s.id)
        group_key = str(s.meta.get("conv_id") or s.id)
        s.split = _split_from_group(group_key, val_ratio)
        out.append(s)
    return out


def summarize_coverage(samples: Iterable[SemanticSample]) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for s in samples:
        counts[f"{s.task}|{s.lang}|label={s.label}|{s.split}"] += 1
    return dict(sorted(counts.items()))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Ingest open-source corpora into Phase 6 JSONL.")
    ap.add_argument("--out", required=True, help="Output JSONL path.")
    ap.add_argument("--swda-zip", default="data/phase6/raw_open/swda_repo/swda.zip", help="Path to SwDA swda.zip.")
    ap.add_argument("--kdconv-dir", default="data/phase6/raw_open/kdconv_repo/data", help="Path to KdConv data dir.")
    ap.add_argument("--ramc-txt-dir", default="data/phase6/raw_open/magicdata_ramc/MDT2021S003/TXT", help="Path to MagicData-RAMC TXT dir.")
    ap.add_argument("--crosswoz-zip", default="data/phase6/raw_open/crosswoz_repo/data.zip", help="Path to CrossWOZ data.zip.")
    ap.add_argument("--sgd-dir", default="data/phase6/raw_open/sgd_repo", help="Path to Google SGD repo dir (train/dev).")
    ap.add_argument("--multiwoz-dir", default="data/phase6/raw_open/multiwoz_repo/data/MultiWOZ_2.2", help="Path to MultiWOZ 2.2 dir (train/dev).")
    ap.add_argument("--swda-bc-max", type=int, default=8000, help="Max English Backchannel samples from SwDA.")
    ap.add_argument("--swda-eou-max", type=int, default=12000, help="Max English EOU samples from SwDA.")
    ap.add_argument("--sgd-eou-max", type=int, default=10000, help="Max English virtual-assistant EOU samples from Google SGD.")
    ap.add_argument("--multiwoz-eou-max", type=int, default=8000, help="Max English task-oriented EOU samples from MultiWOZ 2.2.")
    ap.add_argument("--kdconv-eou-max", type=int, default=8000, help="Max Chinese EOU samples from KdConv.")
    ap.add_argument("--ramc-bc-max", type=int, default=8000, help="Max Chinese Backchannel samples from MagicData-RAMC.")
    ap.add_argument("--ramc-eou-max", type=int, default=6000, help="Max Chinese spoken EOU samples from MagicData-RAMC.")
    ap.add_argument("--crosswoz-eou-max", type=int, default=6000, help="Max Chinese task-oriented EOU samples from CrossWOZ.")
    ap.add_argument(
        "--eval-bench-dirs",
        nargs="*",
        default=list(DEFAULT_EVAL_BENCH_DIRS),
        help="Held-out benchmark directories excluded for anti-leakage.",
    )
    ap.add_argument("--val-ratio", type=float, default=0.1, help="Conversation-grouped validation ratio.")
    ap.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = ap.parse_args(argv)

    raw_samples: List[SemanticSample] = []
    raw_samples.extend(extract_swda_samples(args.swda_zip, max_bc=args.swda_bc_max, max_eou=args.swda_eou_max, seed=args.seed))
    raw_samples.extend(extract_sgd_multiwoz_samples(args.sgd_dir, source_prefix="sgd", max_eou=args.sgd_eou_max, seed=args.seed))
    raw_samples.extend(extract_sgd_multiwoz_samples(args.multiwoz_dir, source_prefix="multiwoz", max_eou=args.multiwoz_eou_max, seed=args.seed))
    raw_samples.extend(extract_kdconv_samples(args.kdconv_dir, max_eou=args.kdconv_eou_max, seed=args.seed))
    raw_samples.extend(extract_ramc_samples(args.ramc_txt_dir, max_bc=args.ramc_bc_max, max_eou=args.ramc_eou_max, seed=args.seed))
    raw_samples.extend(extract_crosswoz_samples(args.crosswoz_zip, max_eou=args.crosswoz_eou_max, seed=args.seed))

    forbidden = load_forbidden_texts(args.eval_bench_dirs)
    clean_samples, dropped = filter_leakage(raw_samples, forbidden)
    final_samples = deduplicate_and_split(clean_samples, val_ratio=args.val_ratio)
    written = write_jsonl(args.out, final_samples)

    summary = summarize_coverage(final_samples)
    print(f"wrote {written} open-source samples (leaked_dropped={dropped}, forbidden_index={len(forbidden)}) -> {args.out}")
    for key, val in summary.items():
        print(f"  {key}: {val}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
