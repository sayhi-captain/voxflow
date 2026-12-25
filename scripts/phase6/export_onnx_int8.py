#!/usr/bin/env python3
"""Phase 6 Slice 6.3 INT8 ONNX exporter & parity/latency gate verifier.

Consumes a checkpoint directory written by `train_dual_head.py` and produces a
drop-in `UNIFIED_SEMANTIC_MODEL_DIR` bundle:
  - `model_q8.onnx` (dynamic INT8 quantized dual-head encoder)
  - `tokenizer.json`
  - `languages.json`
  - `export_report.json` (artifact size, FP32-vs-INT8 parity, CPU P50/P95 ms)

Output names (`eou_logits`, `bc_logits`) and input names (`input_ids`,
`attention_mask`) match `UnifiedSemanticONNXAdapter` in `inference-worker/server.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from train_dual_head import build_dual_head_model, format_bc_input, format_eou_input  # noqa: E402


DEFAULT_PROBE_INPUTS: Tuple[Tuple[str, str, str], ...] = (
    ("eou", "Could you share your phone number?", "my phone number is 415"),
    ("eou", "Could you share your phone number?", "my phone number is 415 555 0199 that is all"),
    ("eou", "请问今天需要帮您办理什么业务？", "帮我查一下这个 PR 的"),
    ("eou", "请问今天需要帮您办理什么业务？", "帮我查一下这个 PR 的 CI 状态为什么挂了"),
    ("bc", "您的套餐每月包含三十G流量，接下来介绍资费。", "嗯嗯"),
    ("bc", "您的套餐每月包含三十G流量，接下来介绍资费。", "停一下"),
    ("bc", "请问您确认现在取消这笔订单吗？", "好"),
    ("bc", "Let me walk you through the refund timeline.", "wait hold on"),
)


def _sigmoid(x: float) -> float:
    clamped = max(-60.0, min(60.0, float(x)))
    return 1.0 / (1.0 + math.exp(-clamped))


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    idx = (len(ordered) - 1) * max(0.0, min(100.0, pct)) / 100.0
    lo = int(math.floor(idx))
    hi = min(len(ordered) - 1, lo + 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _encode_probe(tokenizer: Any, np_mod: Any, task: str, agent: str, user: str) -> Dict[str, Any]:
    text = format_eou_input(agent, user) if task == "eou" else format_bc_input(agent, user)
    max_len = 128 if task == "eou" else 64
    enc = tokenizer.encode(text)
    ids = enc.ids[:max_len] or [0]
    arr = np_mod.array([ids], dtype=np_mod.int64)
    return {"input_ids": arr, "attention_mask": np_mod.ones_like(arr, dtype=np_mod.int64)}


def verify_parity_and_latency(
    fp32_path: str,
    int8_path: str,
    tokenizer_json_path: str,
    bench_runs: int = 100,
    intra_threads: int = 2,
) -> Dict[str, Any]:
    """Compare FP32 vs INT8 ONNX outputs and measure CPU P50/P95 latency."""
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tokenizer_json_path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, intra_threads)
    opts.inter_op_num_threads = 1
    sess_fp32 = ort.InferenceSession(fp32_path, sess_options=opts, providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(int8_path, sess_options=opts, providers=["CPUExecutionProvider"])

    eou_diffs: List[float] = []
    bc_diffs: List[float] = []
    probe_feeds: List[Dict[str, Any]] = []
    for task, agent, user in DEFAULT_PROBE_INPUTS:
        feeds = _encode_probe(tok, np, task, agent, user)
        probe_feeds.append(feeds)
        fp_eou, fp_bc = sess_fp32.run(None, feeds)
        q8_eou, q8_bc = sess_int8.run(None, feeds)
        eou_diffs.append(abs(_sigmoid(float(np.squeeze(fp_eou))) - _sigmoid(float(np.squeeze(q8_eou)))))
        bc_diffs.append(abs(_sigmoid(float(np.squeeze(fp_bc))) - _sigmoid(float(np.squeeze(q8_bc)))))

    # Warmup
    for feeds in probe_feeds[:4]:
        sess_int8.run(None, feeds)

    latencies_ms: List[float] = []
    for i in range(max(1, bench_runs)):
        feeds = probe_feeds[i % len(probe_feeds)]
        t0 = time.perf_counter()
        sess_int8.run(None, feeds)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "max_eou_prob_diff": round(max(eou_diffs) if eou_diffs else 0.0, 5),
        "max_bc_prob_diff": round(max(bc_diffs) if bc_diffs else 0.0, 5),
        "cpu_p50_ms": round(percentile(latencies_ms, 50.0), 2),
        "cpu_p95_ms": round(percentile(latencies_ms, 95.0), 2),
        "cpu_p99_ms": round(percentile(latencies_ms, 99.0), 2),
        "bench_runs": bench_runs,
        "intra_threads": intra_threads,
    }


def export_checkpoint(
    ckpt_dir: str,
    out_dir: str,
    opset: int = 17,
    keep_fp32: bool = False,
    max_size_mb: float = 100.0,
    max_p95_ms: float = 25.0,
    bench_runs: int = 100,
    intra_threads: int = 2,
) -> Dict[str, Any]:
    """Export trained dual-head PyTorch checkpoint to INT8 ONNX and validate Phase 6 gates."""
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    cfg_path = os.path.join(ckpt_dir, "dual_head_config.json")
    state_path = os.path.join(ckpt_dir, "model_state.pt")
    tok_src = os.path.join(ckpt_dir, "tokenizer.json")
    if not os.path.isfile(cfg_path) or not os.path.isfile(state_path):
        raise FileNotFoundError(f"checkpoint directory {ckpt_dir!r} missing dual_head_config.json or model_state.pt")
    if not os.path.isfile(tok_src):
        raise FileNotFoundError(f"checkpoint directory {ckpt_dir!r} missing tokenizer.json")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    model = build_dual_head_model(
        cfg["backbone"],
        pooling=cfg.get("pooling", "mean"),
        dropout=0.0,
    )
    state = torch.load(state_path, map_location="cpu")
    model.load_state_dict(state)
    eou_temp = float(cfg.get("eou_temperature", 1.0))
    if math.isfinite(eou_temp) and eou_temp > 0.0 and not math.isclose(eou_temp, 1.0):
        with torch.no_grad():
            model.eou_head.weight.div_(eou_temp)
            if model.eou_head.bias is not None:
                model.eou_head.bias.div_(eou_temp)
    model.eval()

    os.makedirs(out_dir, exist_ok=True)
    fp32_path = os.path.join(out_dir, "model.onnx")
    int8_path = os.path.join(out_dir, "model_q8.onnx")

    dummy_ids = torch.ones((1, 16), dtype=torch.long)
    dummy_mask = torch.ones((1, 16), dtype=torch.long)
    export_kwargs: Dict[str, Any] = {
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["eou_logits", "bc_logits"],
        "dynamic_axes": {
            "input_ids": {0: "batch", 1: "seq_len"},
            "attention_mask": {0: "batch", 1: "seq_len"},
            "eou_logits": {0: "batch"},
            "bc_logits": {0: "batch"},
        },
        "opset_version": opset,
        "do_constant_folding": True,
    }
    import inspect

    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(model, (dummy_ids, dummy_mask), fp32_path, **export_kwargs)

    # Exclude sensitive final classification heads from INT8 quantization (negligible size, large parity gain).
    exclude_nodes: List[str] = []
    try:
        import onnx

        graph = onnx.load(fp32_path).graph
        for node in graph.node:
            haystack = " ".join([node.name, *node.input, *node.output]).lower()
            if any(k in haystack for k in ("eou_head", "bc_head", "eou_logits", "bc_logits")):
                if node.name:
                    exclude_nodes.append(node.name)
    except Exception:
        exclude_nodes = []

    quantize_dynamic(
        model_input=fp32_path,
        model_output=int8_path,
        per_channel=True,
        reduce_range=False,
        weight_type=QuantType.QInt8,
        nodes_to_exclude=exclude_nodes,
    )

    tok_dst = os.path.join(out_dir, "tokenizer.json")
    shutil.copy2(tok_src, tok_dst)
    lang_src = os.path.join(ckpt_dir, "languages.json")
    if os.path.isfile(lang_src):
        shutil.copy2(lang_src, os.path.join(out_dir, "languages.json"))

    fp32_mb = os.path.getsize(fp32_path) / (1024.0 * 1024.0)
    int8_mb = os.path.getsize(int8_path) / (1024.0 * 1024.0)
    perf = verify_parity_and_latency(
        fp32_path,
        int8_path,
        tok_dst,
        bench_runs=bench_runs,
        intra_threads=intra_threads,
    )

    if not keep_fp32 and os.path.isfile(fp32_path):
        os.remove(fp32_path)

    size_pass = int8_mb <= max_size_mb
    latency_pass = perf["cpu_p95_ms"] <= max_p95_ms
    report = {
        "backbone": cfg["backbone"],
        "eou_temperature": eou_temp,
        "per_channel": True,
        "excluded_nodes": exclude_nodes,
        "fp32_size_mb": round(fp32_mb, 2),
        "int8_size_mb": round(int8_mb, 2),
        "size_gate_mb": max_size_mb,
        "size_gate_pass": size_pass,
        "latency_gate_p95_ms": max_p95_ms,
        "latency_gate_pass": latency_pass,
        **perf,
    }
    if not size_pass:
        report["size_note"] = (
            "INT8 artifact exceeds size gate; prune unused vocabulary embeddings to target languages "
            "before re-exporting (see docs/phase6-compact-eou-backchannel-plan.md Section 2.1)."
        )
    with open(os.path.join(out_dir, "export_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Export Phase 6 dual-head checkpoint to INT8 ONNX.")
    ap.add_argument("--ckpt-dir", default="out/phase6-ckpt", help="Checkpoint directory from train_dual_head.py")
    ap.add_argument("--out-dir", default="models/unified-semantic", help="Output UNIFIED_SEMANTIC_MODEL_DIR bundle")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--keep-fp32", action="store_true", help="Keep intermediate FP32 model.onnx alongside model_q8.onnx")
    ap.add_argument("--max-size-mb", type=float, default=100.0, help="INT8 artifact size gate in MB")
    ap.add_argument("--max-p95-ms", type=float, default=25.0, help="CPU P95 latency gate in ms")
    ap.add_argument("--bench-runs", type=int, default=100)
    ap.add_argument("--intra-threads", type=int, default=2)
    args = ap.parse_args(argv)

    report = export_checkpoint(
        ckpt_dir=args.ckpt_dir,
        out_dir=args.out_dir,
        opset=args.opset,
        keep_fp32=args.keep_fp32,
        max_size_mb=args.max_size_mb,
        max_p95_ms=args.max_p95_ms,
        bench_runs=args.bench_runs,
        intra_threads=args.intra_threads,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
