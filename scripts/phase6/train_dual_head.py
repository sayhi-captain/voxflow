#!/usr/bin/env python3
"""Phase 6 Slice 6.3 dual-head multilingual EOU + Backchannel fine-tuning script.

Trains a single compact bidirectional encoder (default:
`ibm-granite/granite-embedding-97m-multilingual-r2`, or any HF encoder such as
`jhu-clsp/mmBERT-small`) with two lightweight linear heads:
  - `eou_head` -> `eou_logits` (turn-completion probability)
  - `bc_head`  -> `bc_logits`  (backchannel vs interruption probability)

Serve-time alignment:
  - EOU input uses the exact NFKC + lowercase + punctuation-stripped format of
    `UnifiedSemanticONNXAdapter.predict_text`: `agent[-200:] [SEP] user` (max 128).
  - BC input preserves `?`/`!` punctuation as in
    `UnifiedSemanticONNXAdapter.classify`: `agent[-120:] [SEP] user` (max 64),
    with optional 30% training-time punctuation drop for anti-shortcut robustness.
  - Exports `model_state.pt`, `dual_head_config.json`, `tokenizer.json`, and
    validation-calibrated `languages.json` for `export_onnx_int8.py`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
import random
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from schema import SemanticSample, normalize_eou_text, read_jsonl  # noqa: E402


_BC_PUNCT_RE = re.compile(r"[.,!?;:。，！？；：]+")


@dataclass(frozen=True)
class TrainConfig:
    backbone: str = "ibm-granite/granite-embedding-97m-multilingual-r2"
    pooling: str = "mean"
    dropout: float = 0.1
    eou_max_len: int = 128
    bc_max_len: int = 64
    epochs: int = 3
    batch_size: int = 32
    eval_batch_size: int = 64
    lr: float = 3e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    eou_soft_alpha: float = 0.5
    bc_interrupt_weight: float = 1.5
    bc_loss_weight: float = 1.0
    bc_punct_drop_prob: float = 0.30
    context_drop_prob: float = 0.35
    label_smoothing: float = 0.03
    grad_clip: float = 1.0
    seed: int = 42


def format_eou_input(agent_text: str, user_text: str) -> str:
    """Format EOU input identically to `UnifiedSemanticONNXAdapter.predict_text`."""
    u = normalize_eou_text(user_text)
    a = normalize_eou_text(agent_text)[-200:]
    return f"{a} [SEP] {u}" if a else u


def format_bc_input(
    agent_text: str,
    user_text: str,
    drop_punct: bool = False,
) -> str:
    """Format BC input identically to `UnifiedSemanticONNXAdapter.classify`."""
    raw = (user_text or "").strip()
    if drop_punct:
        stripped = _BC_PUNCT_RE.sub("", raw).strip()
        if stripped:
            raw = stripped
    a = (agent_text or "").strip()[-120:]
    return f"{a} [SEP] {raw}" if a else raw


def _base_lang(lang: str) -> str:
    raw = (lang or "").strip().lower()
    if not raw or raw == "multi":
        return "multi"
    if raw == "zh-en":
        return "zh-en"
    return raw.split("-")[0]


def _f1_at_threshold(probs: Sequence[float], labels: Sequence[int], thresh: float) -> Tuple[float, float, float]:
    tp = fp = fn = tn = 0
    for p, y in zip(probs, labels):
        pred = 1 if p >= thresh else 0
        if pred == 1 and y == 1:
            tp += 1
        elif pred == 1 and y == 0:
            fp += 1
        elif pred == 0 and y == 1:
            fn += 1
        else:
            tn += 1
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / max(len(labels), 1)
    neg_rec = tn / max(tn + fp, 1)
    return f1, acc, neg_rec


def _macro_f1_at_threshold(probs: Sequence[float], labels: Sequence[int], thresh: float) -> Tuple[float, float, float, float]:
    tp = fp = fn = tn = 0
    for p, y in zip(probs, labels):
        pred = 1 if p >= thresh else 0
        if pred == 1 and y == 1:
            tp += 1
        elif pred == 1 and y == 0:
            fp += 1
        elif pred == 0 and y == 1:
            fn += 1
        else:
            tn += 1
    p1 = tp / max(tp + fp, 1)
    r1 = tp / max(tp + fn, 1)
    f1_1 = (2.0 * p1 * r1 / (p1 + r1)) if (p1 + r1) > 0 else 0.0
    p0 = tn / max(tn + fn, 1)
    r0 = tn / max(tn + fp, 1)
    f1_0 = (2.0 * p0 * r0 / (p0 + r0)) if (p0 + r0) > 0 else 0.0
    acc = (tp + tn) / max(len(labels), 1)
    return 0.5 * (f1_1 + f1_0), f1_1, acc, r0


def calibrate_lang_thresholds(
    probs: Sequence[float],
    labels: Sequence[int],
    langs: Sequence[str],
    grid_steps: int = 31,
    min_thresh: float = 0.35,
    max_thresh: float = 0.65,
) -> Dict[str, Dict[str, float]]:
    """Find per-language EOU thresholds maximizing Macro-F1 within a bounded safe range.

    Output schema matches `_load_lang_thresholds` in `inference-worker/server.py`.
    """
    grouped: Dict[str, Tuple[List[float], List[int]]] = {}
    for p, y, lang in zip(probs, labels, langs):
        code = _base_lang(lang)
        ps, ys = grouped.setdefault(code, ([], []))
        ps.append(float(p))
        ys.append(int(y))

    result: Dict[str, Dict[str, float]] = {}
    span = max(0.0, max_thresh - min_thresh)
    grid = [round(min_thresh + span * i / max(grid_steps - 1, 1), 4) for i in range(grid_steps)]
    for code, (ps, ys) in sorted(grouped.items()):
        if len(ys) < 10 or len(set(ys)) < 2:
            continue
        best_th = 0.5
        best_score = -1.0
        for th in grid:
            macro_f1, _, _, _ = _macro_f1_at_threshold(ps, ys, th)
            if macro_f1 > best_score or (math.isclose(macro_f1, best_score) and abs(th - 0.5) < abs(best_th - 0.5)):
                best_score = macro_f1
                best_th = th
        macro_f1, f1, acc, neg_rec = _macro_f1_at_threshold(ps, ys, best_th)
        result[code] = {
            "threshold": round(best_th, 4),
            "val_macro_f1": round(macro_f1, 4),
            "val_f1": round(f1, 4),
            "val_acc": round(acc, 4),
            "val_hold_recall": round(neg_rec, 4),
            "val_n": len(ys),
        }
    return result


def build_dual_head_model(backbone_name: str, pooling: str = "mean", dropout: float = 0.1):
    """Instantiate the PyTorch dual-head encoder module (lazy-imports torch & transformers)."""
    import torch
    import torch.nn as nn
    from transformers import AutoModel

    class DualHeadSemanticModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = AutoModel.from_pretrained(backbone_name).float()
            hidden = int(self.encoder.config.hidden_size)
            self.pooling = pooling
            self.dropout = nn.Dropout(dropout)
            self.eou_head = nn.Linear(hidden, 1)
            self.bc_head = nn.Linear(hidden, 1)

        def _pool(self, last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            if self.pooling == "cls":
                return last_hidden[:, 0]
            mask = attention_mask.unsqueeze(-1).type_as(last_hidden)
            summed = (last_hidden * mask).sum(dim=1)
            denom = mask.sum(dim=1).clamp(min=1e-6)
            return summed / denom

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            pooled = self.dropout(self._pool(out.last_hidden_state, attention_mask))
            return self.eou_head(pooled), self.bc_head(pooled)

    return DualHeadSemanticModel()


def _compute_batch_loss(
    eou_logits: Any,
    bc_logits: Any,
    task_ids: Any,
    labels: Any,
    soft_probs: Any,
    has_soft: Any,
    cfg: TrainConfig,
) -> Any:
    """Compute masked multi-task loss for mixed EOU + BC minibatches."""
    import torch
    import torch.nn.functional as F

    eps = max(0.0, min(0.2, float(cfg.label_smoothing)))
    total_loss = eou_logits.new_tensor(0.0)
    eou_mask = task_ids == 0
    if bool(eou_mask.any()):
        e_logits = eou_logits[eou_mask].squeeze(-1)
        e_y = labels[eou_mask]
        e_y_smooth = e_y * (1.0 - eps) + 0.5 * eps if eps > 0.0 else e_y
        hard = F.binary_cross_entropy_with_logits(e_logits, e_y_smooth, reduction="none")
        e_has_soft = has_soft[eou_mask]
        if bool(e_has_soft.any()) and cfg.eou_soft_alpha > 0.0:
            soft = F.binary_cross_entropy_with_logits(e_logits, soft_probs[eou_mask], reduction="none")
            blended = cfg.eou_soft_alpha * soft + (1.0 - cfg.eou_soft_alpha) * hard
            e_loss = torch.where(e_has_soft, blended, hard).mean()
        else:
            e_loss = hard.mean()
        total_loss = total_loss + e_loss

    bc_mask = task_ids == 1
    if bool(bc_mask.any()):
        b_logits = bc_logits[bc_mask].squeeze(-1)
        b_y = labels[bc_mask]
        b_y_smooth = b_y * (1.0 - eps) + 0.5 * eps if eps > 0.0 else b_y
        # Up-weight label=0 (interruption) so genuine barge-ins are rarely misclassified as backchannels.
        weights = torch.where(b_y < 0.5, b_y.new_full(b_y.shape, cfg.bc_interrupt_weight), b_y.new_ones(b_y.shape))
        b_loss = (F.binary_cross_entropy_with_logits(b_logits, b_y_smooth, reduction="none") * weights).mean()
        total_loss = total_loss + cfg.bc_loss_weight * b_loss

    return total_loss


def _evaluate_split(
    model: Any,
    tokenizer: Any,
    samples: Sequence[SemanticSample],
    cfg: TrainConfig,
    device: Any,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, float]]]:
    import torch

    model.eval()
    eou_probs: List[float] = []
    eou_labels: List[int] = []
    eou_langs: List[str] = []
    bc_probs: List[float] = []
    bc_labels: List[int] = []

    with torch.no_grad():
        for start in range(0, len(samples), cfg.eval_batch_size):
            batch = samples[start : start + cfg.eval_batch_size]
            texts = [
                format_eou_input(s.agent_text, s.user_text)
                if s.task == "eou"
                else format_bc_input(s.agent_text, s.user_text, drop_punct=False)
                for s in batch
            ]
            enc = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=cfg.eou_max_len,
                return_tensors="pt",
            )
            eou_logits, bc_logits = model(
                enc["input_ids"].to(device),
                enc["attention_mask"].to(device),
            )
            ep = torch.sigmoid(eou_logits.squeeze(-1)).cpu().tolist()
            bp = torch.sigmoid(bc_logits.squeeze(-1)).cpu().tolist()
            if isinstance(ep, float):
                ep = [ep]
                bp = [bp]
            for s, p_eou, p_bc in zip(batch, ep, bp):
                if s.label is None:
                    continue
                if s.task == "eou":
                    eou_probs.append(float(p_eou))
                    eou_labels.append(int(s.label))
                    eou_langs.append(s.lang)
                else:
                    bc_probs.append(float(p_bc))
                    bc_labels.append(int(s.label))

    eou_f1, eou_acc, eou_hold_rec = _f1_at_threshold(eou_probs, eou_labels, 0.5)
    bc_f1, bc_acc, bc_int_rec = _f1_at_threshold(bc_probs, bc_labels, 0.5)
    lang_cal = calibrate_lang_thresholds(eou_probs, eou_labels, eou_langs)
    metrics = {
        "eou_n": len(eou_labels),
        "eou_acc": round(eou_acc, 4),
        "eou_f1": round(eou_f1, 4),
        "eou_hold_recall": round(eou_hold_rec, 4),
        "bc_n": len(bc_labels),
        "bc_acc": round(bc_acc, 4),
        "bc_f1": round(bc_f1, 4),
        "bc_interrupt_recall": round(bc_int_rec, 4),
        "combined_score": round(0.5 * eou_f1 + 0.5 * (0.5 * bc_f1 + 0.5 * bc_int_rec), 4),
    }
    return metrics, lang_cal


def _make_collate_fn(tokenizer: Any, cfg: TrainConfig, rng: random.Random, is_train: bool):
    import torch

    def collate(batch: Sequence[SemanticSample]) -> Dict[str, Any]:
        texts: List[str] = []
        task_ids: List[int] = []
        labels: List[float] = []
        soft_probs: List[float] = []
        has_soft: List[bool] = []
        for s in batch:
            # Randomly drop agent_text during training so context-free turns (e.g. user-first
            # speech, eot-bench, sid-bench) remain in-distribution, while preserving agent_text
            # on contextual minimal pairs whose label depends on agent_text.
            drop_ctx = (
                is_train
                and cfg.context_drop_prob > 0.0
                and s.source != "synth_bc_contextual"
                and (rng.random() < cfg.context_drop_prob)
            )
            agent_text = "" if drop_ctx else s.agent_text
            if s.task == "eou":
                texts.append(format_eou_input(agent_text, s.user_text))
                task_ids.append(0)
            else:
                drop = is_train and (rng.random() < cfg.bc_punct_drop_prob)
                texts.append(format_bc_input(agent_text, s.user_text, drop_punct=drop))
                task_ids.append(1)
            labels.append(float(s.label if s.label is not None else 0))
            if s.soft_prob is not None:
                soft_probs.append(float(s.soft_prob))
                has_soft.append(True)
            else:
                soft_probs.append(0.5)
                has_soft.append(False)

        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=cfg.eou_max_len,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "task_ids": torch.tensor(task_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.float32),
            "soft_probs": torch.tensor(soft_probs, dtype=torch.float32),
            "has_soft": torch.tensor(has_soft, dtype=torch.bool),
        }

    return collate


def train(data_path: str, out_dir: str, cfg: TrainConfig, device_str: str = "auto") -> Dict[str, Any]:
    """Run full dual-head multi-task training and save best checkpoint artifacts."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if device_str == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_str)

    all_samples = [s for s in read_jsonl(data_path) if s.label is not None]
    train_samples = [s for s in all_samples if s.split == "train"]
    val_samples = [s for s in all_samples if s.split == "val"]
    if not train_samples or not val_samples:
        raise ValueError(f"dataset {data_path!r} must contain non-empty train ({len(train_samples)}) and val ({len(val_samples)}) splits")

    tokenizer = AutoTokenizer.from_pretrained(cfg.backbone, use_fast=True)
    model = build_dual_head_model(cfg.backbone, pooling=cfg.pooling, dropout=cfg.dropout).to(device)
    rng = random.Random(cfg.seed)
    loader = DataLoader(
        train_samples,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=_make_collate_fn(tokenizer, cfg, rng, is_train=True),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total_steps = max(1, len(loader) * cfg.epochs)
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    os.makedirs(out_dir, exist_ok=True)
    best_score = -1.0
    history: List[Dict[str, Any]] = []
    best_metrics: Dict[str, Any] = {}
    best_langs: Dict[str, Dict[str, float]] = {}

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            eou_logits, bc_logits = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
            )
            loss = _compute_batch_loss(
                eou_logits,
                bc_logits,
                batch["task_ids"].to(device),
                batch["labels"].to(device),
                batch["soft_probs"].to(device),
                batch["has_soft"].to(device),
                cfg,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())
            if step % 100 == 0 or step == len(loader):
                print(f"[epoch {epoch}/{cfg.epochs} step {step}/{len(loader)}] loss={running_loss / step:.4f}")

        val_metrics, lang_cal = _evaluate_split(model, tokenizer, val_samples, cfg, device)
        val_metrics["epoch"] = epoch
        val_metrics["train_loss"] = round(running_loss / max(len(loader), 1), 4)
        history.append(val_metrics)
        print(f"[epoch {epoch} val] {json.dumps(val_metrics, ensure_ascii=False)}")

        if val_metrics["combined_score"] > best_score:
            best_score = val_metrics["combined_score"]
            best_metrics = dict(val_metrics)
            best_langs = lang_cal
            torch.save(model.state_dict(), os.path.join(out_dir, "model_state.pt"))
            tokenizer.save_pretrained(out_dir)
            with open(os.path.join(out_dir, "dual_head_config.json"), "w", encoding="utf-8") as f:
                json.dump(asdict(cfg), f, indent=2, ensure_ascii=False)
            with open(os.path.join(out_dir, "languages.json"), "w", encoding="utf-8") as f:
                json.dump(best_langs, f, indent=2, ensure_ascii=False)

    summary = {"best": best_metrics, "history": history, "languages": best_langs, "config": asdict(cfg)}
    with open(os.path.join(out_dir, "train_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Train Phase 6 dual-head EOU + Backchannel encoder.")
    ap.add_argument("--data", default="data/phase6/train_all.jsonl", help="Merged JSONL dataset with train/val splits")
    ap.add_argument("--out-dir", default="out/phase6-ckpt", help="Output directory for best checkpoint & tokenizer")
    ap.add_argument("--backbone", default=TrainConfig.backbone, help="HuggingFace encoder backbone ID or local path")
    ap.add_argument("--pooling", choices=("mean", "cls"), default=TrainConfig.pooling)
    ap.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    ap.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    ap.add_argument("--eval-batch-size", type=int, default=TrainConfig.eval_batch_size)
    ap.add_argument("--lr", type=float, default=TrainConfig.lr)
    ap.add_argument("--eou-soft-alpha", type=float, default=TrainConfig.eou_soft_alpha)
    ap.add_argument("--bc-interrupt-weight", type=float, default=TrainConfig.bc_interrupt_weight)
    ap.add_argument("--bc-punct-drop-prob", type=float, default=TrainConfig.bc_punct_drop_prob)
    ap.add_argument("--context-drop-prob", type=float, default=TrainConfig.context_drop_prob)
    ap.add_argument("--label-smoothing", type=float, default=TrainConfig.label_smoothing)
    ap.add_argument("--device", default="auto", help="Target device: auto, cuda, mps, or cpu")
    ap.add_argument("--seed", type=int, default=TrainConfig.seed)
    args = ap.parse_args(argv)

    cfg = TrainConfig(
        backbone=args.backbone,
        pooling=args.pooling,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        lr=args.lr,
        eou_soft_alpha=args.eou_soft_alpha,
        bc_interrupt_weight=args.bc_interrupt_weight,
        bc_punct_drop_prob=args.bc_punct_drop_prob,
        context_drop_prob=args.context_drop_prob,
        label_smoothing=args.label_smoothing,
        seed=args.seed,
    )
    summary = train(args.data, args.out_dir, cfg, device_str=args.device)
    print(f"training complete; best checkpoint saved to {args.out_dir}: {summary['best']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
