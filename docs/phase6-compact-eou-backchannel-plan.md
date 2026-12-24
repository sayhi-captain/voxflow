# Route A: Compact Dual-Head Multilingual Semantic Model Plan (Replacing the 0.5B Backbone)

<p align="center">
  <strong>English</strong> | <a href="./phase6-compact-eou-backchannel-plan.zh-CN.md">简体中文</a>
</p>

> **Local Personal Learning & LiveKit License Notice**: This project is **strictly for local personal learning and research — no commercial use and no public release or redistribution of model weights or distilled derivatives**. Note that `livekit/turn-detector` is governed by the LiveKit Model License, which restricts standalone use outside LiveKit Agents and prohibits using its outputs to develop non-LiveKit models (with no personal/non-commercial carve-out). Any teacher-distillation experiment in Slice 6.2 is therefore strictly private/local-only and will **never** be published or distributed; any publishable/external path must disable LiveKit (`TEXT_EOU_MODEL_DIR=off`) and train solely on human or permissively-licensed labels (or scope Phase 6 to the backchannel/interruption head only).  
> **Status**: Slice 6.1 (confidence short-circuit gating & bidirectional ONNX backchannel gray-zone pre-filtering) **completed**; Slices 6.2–6.4 (data pipeline, compact encoder fine-tuning, and INT8 drop-in replacement) planned for Phase 6.  
> **Goal**: Replace the `378 MB` `Qwen2.5-0.5B` text EOU model and avoid mounting a separate 4th semantic backchannel model by introducing a single compact multilingual dual-head encoder (`< 100 MB` INT8 ONNX, `8–20 ms` CPU latency), increasing CPU-only concurrency by **3–5×** and cutting per-worker RSS by **70%+** without regressing G1 / G2 / G2-CS / G2-ML gates.

## 1. Bottleneck Analysis & Motivation

In CPU-only deployments, memory and concurrency in `inference-worker` are dominated by `turn-detector-v0.4.1-intl` (`Qwen2.5-0.5B` INT8 ONNX):

| Dimension | Baseline (0.5B Decoder + Heuristic BC) | Slice 6.1 Gating (Completed) | Route A Target (Dual-Head Encoder) |
| :--- | :--- | :--- | :--- |
| **Model Artifact Size** | `378 MB` (Text EOU only) | `378 MB` | **`40–100 MB`** (Unified EOU + Backchannel) |
| **Per-Worker RSS** | `600 MB–1.0 GB` (scales linearly with `INFER_WORKERS`) | `600 MB–1.0 GB` | **`< 200 MB`** |
| **CPU Inference Latency** | `80–150 ms` (4-vCPU x86 cloud host) | Skips `audio_prob <= 0.15` & unfinalized partials (`skip_high=1.0` keeps semantic veto active on high-audio pauses) | **`8–20 ms`** (P95 `<= 25 ms`) |
| **Semantic Backchannel** | Zero-weight structural heuristic + optional `VOXFLOW_BARGE_ESCAPE_PHRASES` / `INFER_ESCAPE_PHRASES` | Bidirectional gray-zone pre-filter active | **Native semantic head** sharing the same forward backbone |
| **8C16G Concurrency Target** | Unmeasured baseline (verify via `make worker-load`) | Unmeasured baseline (verify via `make worker-load`) | **150–250+ calls** (verified via `bench/worker_load_test.go`) |

## 2. Backbone Selection & Dual-Head Architecture

### 2.1 Candidate Backbones

- **Primary choice: `ibm-granite/granite-embedding-97m-multilingual-r2`** (Apache-2.0, 97M total parameters, 180K pruned vocabulary, 200+ languages, estimated ~`95 MB` INT8 — pending export verification; tight margin to the `<= 100 MB` gate, so keep vocab pruning as fallback if INT8 exceeds 100 MB).
- **Alternative**: `jhu-clsp/mmBERT-small` (ModernBERT multilingual encoder; `140M` total parameters = `42M` Transformer + `98M` embedding table; requires vocabulary pruning to target languages before INT8 export to meet the `<= 100 MB` gate).
- **Why not a tiny 135M Decoder**: Autoregressive decoders under 150M parameters underperform bidirectional multilingual encoders on Chinese and code-switched semantics, while turn/backchannel classification is inherently a bidirectional classification task.

### 2.2 Dual-Head Multi-Task Layout

Attach two lightweight linear classification heads on top of the shared encoder pooled representation (loaded via a dedicated `UNIFIED_SEMANTIC_MODEL_DIR` adapter rather than reusing the causal `<|im_end|>` `TextEOUONNXPredictor`):

1. **EOU Head (`eou_logit`)**: Input `agent_text[-200:] [SEP] normalized_user_text` (max `128` tokens) → predicts calibrated turn-completion probability `text_prob ∈ (0, 1)`, replacing `turn-detector-v0.4.1-intl` behind `UNIFIED_SEMANTIC_MODEL_DIR`.
2. **Backchannel Head (`bc_logit`)**: Input `agent_text[-120:] [SEP] raw_overlap_text` (max `64` tokens, retaining `?`/`!` prosodic punctuation) → predicts `is_backchannel` probability, replacing a separate `ONNXBackchannelClassifier`.

### 2.3 `inference-worker` Integration Contract

- Preserves the existing confidence short-circuit gate (`INFER_TEXT_EOU_SKIP_LOW` / `INFER_TEXT_EOU_SKIP_HIGH` + `_has_trailing_digits` guard) and backchannel gray-zone pre-filter so even the compact encoder runs only on genuinely ambiguous turns.
- Adds a unified loader (`UNIFIED_SEMANTIC_MODEL_DIR` detecting dual outputs `eou_logits` / `bc_logits`) in `inference-worker/server.py` while remaining 100% backwards-compatible with `TEXT_EOU_MODEL_DIR` and `BACKCHANNEL_MODEL_DIR`.

## 3. Dataset Strategy (70–80% Open-Source + 20–30% Custom)

### 3.1 Open-Source Foundation

| Task | Dataset | Scale & Coverage | Role & Leakage Rule |
| :--- | :--- | :--- | :--- |
| **EOU Audio + Text** | `pipecat-ai/smart-turn-data-v3.2-train` | 271k clips across 23 languages | Multilingual turn-completion alignment & transcript extraction |
| **EOU Truncated Text** | SpokenWOZ, MultiWOZ, DailyDialog, LCCC (ZH) | Hundreds of thousands of spoken turns | Random word-boundary splits (incomplete vs. complete) scored with teacher soft labels |
| **Backchannel** | Switchboard backchannel annotations (`phiresky/backchannel-prediction`) | Labeled `non-bc` / `dialog-bc` / `monologuing-bc` | English backchannel vs. interruption baseline |
| **Natural Overlap** | CANDOR corpus | 1,656 dyadic conversations, 850+ hrs, ms word timestamps | Real overlapping interruptions & brief continuers |
| **Held-Out Eval Only** | `livekit/eot-bench-data` (2,088 EN+ZH turns) | Real human-to-agent dialogues | **Strictly excluded from training**; reserved for G1 regression gate |

### 3.2 Mandatory Custom / Domain Data

1. **Structured Dictation Mid-Turn Pauses (10k–20k synthetic pairs)**: Phone numbers, verification codes, order IDs, emails, and addresses in EN, ZH, and code-switching, mixing spoken-word and digit formats (`"42"` vs. `"forty two"` / `"四十二"`).
2. **Production Noisy ASR Logs (2k–5k anonymized turns)**: Sampled from live Deepgram / Gladia transcripts containing homophones, disfluencies, code-switching, and missing punctuation—focusing on hard false-interruption and premature-cut failures.
3. **ZH & Code-Switched Short Interruption Contrast Pairs (2k–3k per class)**: Bridges the English/Japanese skew in public backchannel corpora by contrasting 1–3 char continuers (`"嗯嗯/对/好的/行"`) against brief flat interruptions (`"不对/等等/停下/换一个"`) conditioned on `agent_text`.

## 4. Distillation, Fine-Tuning & Quantization Recipe

1. **Teacher Soft-Label Distillation**:
   - Score EOU training examples with `livekit/turn-detector-v0.4.1-intl` (optionally assisted by a larger LLM on hard edge cases) to obtain continuous soft probabilities $p_{\text{teacher}}$.
   - Train the EOU head with `α · KL(p_student || p_teacher) + (1 - α) · BCE(y)` and the Backchannel head with recall-weighted `BCE` to protect genuine interruption recall.
2. **Anti-Shortcut Preprocessing Alignment**:
   - EOU branch enforces identical train/serve normalization: **NFKC + lowercase + strip all punctuation**, preventing shortcut reliance on ASR periods.
   - Backchannel branch retains `?`/`!` while randomly dropping punctuation on 30% of training samples so unpunctuated brief interruptions are still caught semantically.
3. **INT8 Quantization & Calibration**:
   - Export ONNX (`model_q8.onnx` + `tokenizer.json` + `languages.json`) with row-wise INT8 vocabulary embeddings and QAT / static-calibrated INT8 linear layers.
   - Re-calibrate per-language thresholds in `languages.json` on the validation split so output probabilities align cleanly with `fuse_eou_probs`.

## 5. Iteration Milestones & Exit Gates

| Slice | Deliverable | Exit Criteria | Status |
| :--- | :--- | :--- | :--- |
| **Slice 6.1** | `HybridEOUPredictor` confidence short-circuit gating (`INFER_TEXT_EOU_SKIP_LOW/HIGH` + trailing-digit bypass) & `ONNXBackchannelClassifier` gray-zone pre-filter | Unit tests pass; G1/G2 verdicts preserved | **Completed** |
| **Slice 6.2** | Offline data pipeline & teacher soft-label distillation scripts (open-source cleaning + structured dictation / ZH contrast synthesis) | 100k+ balanced anonymized examples; zero `eot-bench` leakage | Planned |
| **Slice 6.3** | Dual-head `granite-embedding-97m-multilingual-r2` (or vocab-pruned `mmBERT-small`) fine-tuning, INT8 ONNX export & `UNIFIED_SEMANTIC_MODEL_DIR` adapter | Artifact `<= 100 MB`; CPU P95 `<= 25 ms`; per-worker RSS `<= 200 MB` | Planned |
| **Slice 6.4** | Full virtual-clock gate & live worker concurrency load verification (`bench/worker_load_test.go`, `make worker-load`) | **G1** (PIR `-50%+`, Gap P50 `<= +100 ms`), **G2 / G2-CS / G2-ML** PASS; `>= 150` steady concurrent calls on 8C16G CPU with measured RSS & P95 | Planned |
