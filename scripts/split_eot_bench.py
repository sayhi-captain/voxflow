#!/usr/bin/env python3
"""Deterministically split livekit/eot-bench-data into dev (30%) and held-out test (70%).

Stratifies by language prefix (e.g. ``en``, ``zh``) using a fixed random seed
so threshold tuning on ``eot_dev.json`` never leaks into ``eot_test.json``.

Usage:
    python3 scripts/split_eot_bench.py \
        --manifest eval/datasets/eot-bench/manifest.json \
        --out-dir out/splits \
        --dev-ratio 0.30 \
        --seed 42
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
import random
from typing import Dict, List


def _item_lang(item: Dict[str, str], manifest_dir: str) -> str:
    item_id = str(item.get("id", ""))
    if "-" in item_id:
        prefix = item_id.split("-", 1)[0].strip().lower()
        if prefix:
            return prefix
    ann_path = os.path.join(manifest_dir, item.get("annotation", ""))
    if os.path.isfile(ann_path):
        with open(ann_path, "r", encoding="utf-8") as f:
            ann = json.load(f)
        lang = str(ann.get("language", "")).split("-")[0].strip().lower()
        if lang:
            return lang
    return "unknown"


def _rewrite_item(item: Dict[str, str], manifest_dir: str, out_dir: str) -> Dict[str, str]:
    abs_ann = os.path.abspath(os.path.join(manifest_dir, item["annotation"]))
    rel_ann = os.path.relpath(abs_ann, os.path.abspath(out_dir))
    return {"id": item["id"], "annotation": rel_ann}


def split_manifest(
    manifest_path: str,
    out_dir: str,
    dev_ratio: float = 0.30,
    seed: int = 42,
) -> Dict[str, int]:
    manifest_abs = os.path.abspath(manifest_path)
    manifest_dir = os.path.dirname(manifest_abs)
    with open(manifest_abs, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    by_lang: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for item in manifest.get("items", []):
        by_lang[_item_lang(item, manifest_dir)].append(item)

    rng = random.Random(seed)
    dev_items: List[Dict[str, str]] = []
    test_items: List[Dict[str, str]] = []

    for lang in sorted(by_lang.keys()):
        group = sorted(by_lang[lang], key=lambda x: x["id"])
        rng.shuffle(group)
        n_dev = int(round(len(group) * dev_ratio))
        dev_group = sorted(group[:n_dev], key=lambda x: x["id"])
        test_group = sorted(group[n_dev:], key=lambda x: x["id"])
        dev_items.extend(_rewrite_item(it, manifest_dir, out_dir) for it in dev_group)
        test_items.extend(_rewrite_item(it, manifest_dir, out_dir) for it in test_group)

    os.makedirs(out_dir, exist_ok=True)
    dev_pct = int(round(dev_ratio * 100))
    test_pct = 100 - dev_pct

    dev_out = {
        "name": f"eot-bench-dev-{dev_pct}",
        "lang": manifest.get("lang", "multi"),
        "synthetic": bool(manifest.get("synthetic", False)),
        "items": dev_items,
    }
    test_out = {
        "name": f"eot-bench-test-{test_pct}",
        "lang": manifest.get("lang", "multi"),
        "synthetic": bool(manifest.get("synthetic", False)),
        "items": test_items,
    }

    dev_path = os.path.join(out_dir, "eot_dev.json")
    test_path = os.path.join(out_dir, "eot_test.json")
    with open(dev_path, "w", encoding="utf-8") as f:
        json.dump(dev_out, f, indent=2)
        f.write("\n")
    with open(test_path, "w", encoding="utf-8") as f:
        json.dump(test_out, f, indent=2)
        f.write("\n")

    return {"total": len(dev_items) + len(test_items), "dev": len(dev_items), "test": len(test_items)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Stratified dev/test split for eot-bench-data.")
    parser.add_argument("--manifest", default="eval/datasets/eot-bench/manifest.json")
    parser.add_argument("--out-dir", default="out/splits")
    parser.add_argument("--dev-ratio", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = split_manifest(args.manifest, args.out_dir, dev_ratio=args.dev_ratio, seed=args.seed)
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
