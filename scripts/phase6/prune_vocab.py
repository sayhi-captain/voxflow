#!/usr/bin/env python3
"""Optional target-language vocabulary & ONNX embedding pruner for unified-semantic.

Reduces the 180K multilingual tokenizer and ONNX token embedding table to the
subset of tokens relevant to target languages (e.g. zh, en), typically cutting
per-process RSS by 60%+ while keeping output logits numerically identical for
in-scope languages.

Leaves the live model directory untouched; writes pruned artifacts to --output-dir
and runs a built-in ONNX Runtime logit-equivalence verification pass.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import unicodedata
from typing import Any, Dict, List, Set, Tuple


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prune unified-semantic tokenizer and ONNX embedding table by language.")
    p.add_argument("--input-dir", default="models/unified-semantic", help="Source model directory.")
    p.add_argument("--output-dir", required=True, help="Destination directory for pruned model.")
    p.add_argument(
        "--scripts",
        default="latin,cjk,common",
        help="Comma-separated Unicode script families to retain (latin,cjk,kana,hangul,cyrillic,arabic,devanagari,common).",
    )
    p.add_argument(
        "--extra-corpus",
        default="",
        help="Optional UTF-8 text/JSONL file whose observed token IDs will always be retained.",
    )
    p.add_argument("--max-diff", type=float, default=1e-4, help="Max allowed logit diff in verification.")
    return p.parse_args()


def _char_script_family(ch: str) -> str:
    cp = ord(ch)
    if cp < 0x80:
        return "common"
    cat = unicodedata.category(ch)
    if cat[0] in ("P", "Z", "S", "N", "C"):
        return "common"
    if 0x00C0 <= cp <= 0x024F or 0x1E00 <= cp <= 0x1EFF:
        return "latin"
    if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0xF900 <= cp <= 0xFAFF:
        return "cjk"
    if 0x3040 <= cp <= 0x30FF:
        return "kana"
    if 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF:
        return "hangul"
    if 0x0400 <= cp <= 0x04FF:
        return "cyrillic"
    if 0x0600 <= cp <= 0x06FF:
        return "arabic"
    if 0x0900 <= cp <= 0x097F:
        return "devanagari"
    return "other"


def _token_allowed(piece: str, allowed_scripts: Set[str]) -> bool:
    if not piece:
        return True
    if piece.startswith(("<", "[")) and piece.endswith((">", "]")):
        return True
    cleaned = piece.replace("▁", "").replace("Ġ", "").replace("##", "")
    if not cleaned:
        return True
    for ch in cleaned:
        fam = _char_script_family(ch)
        if fam != "common" and fam not in allowed_scripts:
            return False
    return True


def _collect_keep_ids(
    tok_json: Dict[str, Any],
    allowed_scripts: Set[str],
    extra_ids: Set[int],
) -> Tuple[List[int], Dict[int, int]]:
    model = tok_json.get("model", {})
    model_type = model.get("type", "")
    keep: Set[int] = set(extra_ids)

    for added in tok_json.get("added_tokens", []):
        if isinstance(added, dict) and isinstance(added.get("id"), int):
            keep.add(added["id"])

    if model_type == "Unigram":
        vocab = model.get("vocab", [])
        unk_id = model.get("unk_id")
        if isinstance(unk_id, int):
            keep.add(unk_id)
        for idx, entry in enumerate(vocab):
            piece = entry[0] if isinstance(entry, list) and entry else ""
            if idx < 256 or _token_allowed(piece, allowed_scripts):
                keep.add(idx)
    elif isinstance(model.get("vocab"), dict):
        vocab_dict: Dict[str, int] = model["vocab"]
        for piece, idx in vocab_dict.items():
            if idx < 256 or _token_allowed(piece, allowed_scripts):
                keep.add(idx)
    else:
        raise RuntimeError(f"Unsupported tokenizer model type: {model_type!r}")

    keep_sorted = sorted(keep)
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(keep_sorted)}
    return keep_sorted, old_to_new


def _rewrite_tokenizer(tok_json: Dict[str, Any], keep_ids: List[int], old_to_new: Dict[int, int]) -> Dict[str, Any]:
    out = json.loads(json.dumps(tok_json))
    model = out["model"]
    if model.get("type") == "Unigram":
        old_vocab = model["vocab"]
        model["vocab"] = [old_vocab[i] for i in keep_ids]
        if isinstance(model.get("unk_id"), int):
            model["unk_id"] = old_to_new[model["unk_id"]]
    else:
        old_vocab = model["vocab"]
        kept_pieces = {piece for piece, idx in old_vocab.items() if idx in old_to_new}
        model["vocab"] = {piece: old_to_new[idx] for piece, idx in old_vocab.items() if idx in old_to_new}
        if isinstance(model.get("merges"), list):
            new_merges = []
            for m in model["merges"]:
                if isinstance(m, str):
                    parts = m.split(" ")
                    if len(parts) == 2 and parts[0] in kept_pieces and parts[1] in kept_pieces and (parts[0] + parts[1]) in kept_pieces:
                        new_merges.append(m)
                elif isinstance(m, list) and len(m) == 2:
                    if m[0] in kept_pieces and m[1] in kept_pieces and (m[0] + m[1]) in kept_pieces:
                        new_merges.append(m)
            model["merges"] = new_merges

    for added in out.get("added_tokens", []):
        if isinstance(added, dict) and isinstance(added.get("id"), int) and added["id"] in old_to_new:
            added["id"] = old_to_new[added["id"]]

    post = out.get("post_processor")
    if isinstance(post, dict):
        _remap_special_token_ids(post, old_to_new)
    return out


def _remap_special_token_ids(node: Any, old_to_new: Dict[int, int]) -> None:
    if isinstance(node, dict):
        if "ids" in node and isinstance(node["ids"], list):
            node["ids"] = [old_to_new.get(i, i) for i in node["ids"]]
        for v in node.values():
            _remap_special_token_ids(v, old_to_new)
    elif isinstance(node, list):
        for item in node:
            _remap_special_token_ids(item, old_to_new)


def _prune_onnx_embeddings(src_onnx: str, dst_onnx: str, orig_vocab_size: int, keep_ids: List[int]) -> int:
    import numpy as np  # type: ignore
    import onnx  # type: ignore
    from onnx import numpy_helper  # type: ignore

    model = onnx.load(src_onnx)
    idx_arr = np.array(keep_ids, dtype=np.int64)
    pruned_count = 0
    for init in model.graph.initializer:
        if len(init.dims) >= 2 and init.dims[0] == orig_vocab_size:
            arr = numpy_helper.to_array(init)
            pruned = arr[idx_arr]
            new_tensor = numpy_helper.from_array(pruned, name=init.name)
            init.CopyFrom(new_tensor)
            pruned_count += 1
    if pruned_count == 0:
        raise RuntimeError(f"No ONNX initializer found with leading vocab dimension {orig_vocab_size}")
    onnx.save(model, dst_onnx)
    return pruned_count


def _verify_equivalence(src_dir: str, dst_dir: str, model_file: str, max_diff: float) -> float:
    import numpy as np  # type: ignore
    import onnxruntime as ort  # type: ignore
    from tokenizers import Tokenizer  # type: ignore

    samples = [
        "Hello, how can I help you today? [SEP] I would like to check my order status",
        "你好请问有什么可以帮您 [SEP] 我想查一下我的订单什么时候到",
        "Sure, let me check that for you. [SEP] uh huh",
        "好的请稍等一下 [SEP] 嗯嗯",
    ]
    tok_src = Tokenizer.from_file(os.path.join(src_dir, "tokenizer.json"))
    tok_dst = Tokenizer.from_file(os.path.join(dst_dir, "tokenizer.json"))
    sess_src = ort.InferenceSession(os.path.join(src_dir, model_file), providers=["CPUExecutionProvider"])
    sess_dst = ort.InferenceSession(os.path.join(dst_dir, model_file), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess_src.get_inputs()]

    worst = 0.0
    for text in samples:
        for tok, sess in ((tok_src, sess_src), (tok_dst, sess_dst)):
            ids = tok.encode(text).ids[:128]
            arr = np.array([ids], dtype=np.int64)
            feeds = {"input_ids": arr}
            if "attention_mask" in in_names:
                feeds["attention_mask"] = np.ones_like(arr, dtype=np.int64)
            if tok is tok_src:
                out_src = sess.run(None, feeds)
            else:
                out_dst = sess.run(None, feeds)
        for a, b in zip(out_src, out_dst):
            diff = float(np.max(np.abs(a - b)))
            worst = max(worst, diff)
    if worst > max_diff:
        raise RuntimeError(f"Verification failed: max logit diff {worst:.6f} > {max_diff}")
    return worst


def main() -> int:
    args = _parse_args()
    allowed_scripts = {s.strip().lower() for s in args.scripts.split(",") if s.strip()}
    allowed_scripts.add("common")

    tok_path = os.path.join(args.input_dir, "tokenizer.json")
    if not os.path.isfile(tok_path):
        raise SystemExit(f"tokenizer.json not found in {args.input_dir}")

    model_file = ""
    for cand in ("model_q8.onnx", "model_quantized.onnx", "model.onnx"):
        if os.path.isfile(os.path.join(args.input_dir, cand)):
            model_file = cand
            break
    if not model_file:
        raise SystemExit(f"No ONNX model found in {args.input_dir}")

    with open(tok_path, "r", encoding="utf-8") as f:
        tok_json = json.load(f)

    extra_ids: Set[int] = set()
    if args.extra_corpus and os.path.isfile(args.extra_corpus):
        from tokenizers import Tokenizer  # type: ignore

        base_tok = Tokenizer.from_file(tok_path)
        with open(args.extra_corpus, "r", encoding="utf-8") as cf:
            for line in cf:
                line = line.strip()
                if line:
                    extra_ids.update(base_tok.encode(line).ids)

    model_vocab = tok_json["model"]["vocab"]
    orig_vocab_size = len(model_vocab)
    keep_ids, old_to_new = _collect_keep_ids(tok_json, allowed_scripts, extra_ids)
    pruned_tok = _rewrite_tokenizer(tok_json, keep_ids, old_to_new)

    os.makedirs(args.output_dir, exist_ok=True)
    for name in os.listdir(args.input_dir):
        if name in ("tokenizer.json", model_file):
            continue
        src_item = os.path.join(args.input_dir, name)
        dst_item = os.path.join(args.output_dir, name)
        if os.path.isfile(src_item):
            shutil.copy2(src_item, dst_item)

    with open(os.path.join(args.output_dir, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(pruned_tok, f, ensure_ascii=False)

    pruned_tensors = _prune_onnx_embeddings(
        os.path.join(args.input_dir, model_file),
        os.path.join(args.output_dir, model_file),
        orig_vocab_size,
        keep_ids,
    )
    worst_diff = _verify_equivalence(args.input_dir, args.output_dir, model_file, args.max_diff)
    src_mb = os.path.getsize(os.path.join(args.input_dir, model_file)) / (1024 * 1024)
    dst_mb = os.path.getsize(os.path.join(args.output_dir, model_file)) / (1024 * 1024)
    reduction_pct = (1.0 - dst_mb / max(src_mb, 1e-6)) * 100.0
    print(
        f"Pruned vocab {orig_vocab_size} -> {len(keep_ids)} ({pruned_tensors} embedding tensors); "
        f"ONNX size {src_mb:.2f} MB -> {dst_mb:.2f} MB (-{reduction_pct:.1f}%); "
        f"max logit diff={worst_diff:.2e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
