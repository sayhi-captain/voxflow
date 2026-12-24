# Route A: Compact Dual-Head Multilingual Semantic Model Plan (Replacing the 0.5B Backbone)

<p align="center">
  <strong>English</strong> | <a href="./phase6-compact-eou-backchannel-plan.zh-CN.md">简体中文</a>
</p>

> **Status**: **Slices 6.1–6.4 (v2 compact dual-head model) completed and wired into live `.env`** (see [`phase6-dual-head-training-report.md`](./phase6-dual-head-training-report.md) for full training, diagnostics, and baseline comparison).  
> **Goal**: Replace the `378 MB` `Qwen2.5-0.5B` text EOU model and avoid mounting a separate 4th semantic backchannel model by introducing a single compact multilingual dual-head encoder (measured `93.45 MB` INT8 ONNX, `P50=2.33–2.63 ms / P95=3.06–3.16 ms` CPU latency), accelerating CPU semantic inference by **6–8×** and reducing per-worker RSS without regressing G1 / G2 / G2-CS / G2-ML gates.

## 1. Bottleneck Analysis & Motivation

In CPU-only deployments, memory and concurrency in `inference-worker` are dominated by `turn-detector-v0.4.1-intl` (`Qwen2.5-0.5B` INT8 ONNX):

| Dimension | Legacy Baseline (0.5B Decoder + Heuristic BC) | Slice 6.1 Gating (Completed) | Route A Measured (v2 Granite-97M Dual-Head, Wired in `.env`) |
| :--- | :--- | :--- | :--- |
| **Model Artifact Size** | `378 MB` (Text EOU only) | `378 MB` | **`93.45 MB`** (Unified EOU + Backchannel, **PASS `<= 100 MB`**) |
| **Per-Worker RSS** | `905.3 MB` isolated (`1079.8 MB` eval peak) | `905.3 MB` | **`577.0 MB`** (`-36.3%` vs. legacy; includes `291 MB` 180K tokenizer; vocab pruning needed for `<= 200 MB`) |
| **CPU Inference Latency** | `P50=18.50 ms / P95=18.61 ms` (Apple M4) | Skips `audio_prob <= 0.15` & unfinalized partials (`skip_high=1.0` keeps semantic veto) | **EOU `P50=2.33 ms / P95=3.06 ms`; BC `P50=2.63 ms / P95=3.16 ms`** (**PASS `<= 25 ms`**) |
| **Semantic Backchannel** | Zero-weight structural heuristic + optional escape phrases | Bidirectional gray-zone pre-filter active | **Native semantic head** (`sid-bench en 94.7%` / `zh 87.1%`, `wait_interrupt 95.0%`) |
| **8C16G Concurrency Target** | Pending Linux host `make worker-load` | Pending Linux host `make worker-load` | Target **150–250+ calls** (6–8× faster semantic latency; verify on 8C16G via `make worker-load`) |

## 2. Backbone Selection & Dual-Head Architecture

### 2.1 Candidate Backbones

- **Selected backbone: `ibm-granite/granite-embedding-97m-multilingual-r2`** (Apache-2.0, 97M total parameters, 180K vocabulary, 200+ languages; cached offline at `models/hf-granite-97m-r2/`; verified export `372.02 MB` FP32 → **`93.45 MB`** INT8, passing `<= 100 MB` without vocab pruning).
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
| **EOU Truncated Text** | SpokenWOZ, MultiWOZ, DailyDialog, LCCC (ZH) | Hundreds of thousands of spoken turns | Random word-boundary splits (incomplete vs. complete) scored via LLM API labeling |
| **Backchannel** | Switchboard backchannel annotations (`phiresky/backchannel-prediction`) | Labeled `non-bc` / `dialog-bc` / `monologuing-bc` | English backchannel vs. interruption baseline |
| **Natural Overlap** | CANDOR corpus | 1,656 dyadic conversations, 850+ hrs, ms word timestamps | Real overlapping interruptions & brief continuers |
| **Held-Out Eval Only** | `livekit/eot-bench-data` (2,088 EN+ZH turns) | Real human-to-agent dialogues | **Strictly excluded from training**; reserved for G1 regression gate |

### 3.2 Mandatory Custom / Domain Data

1. **Structured Dictation Mid-Turn Pauses (10k–20k synthetic pairs)**: Phone numbers, verification codes, order IDs, emails, and addresses in EN, ZH, and code-switching, mixing spoken-word and digit formats (`"42"` vs. `"forty two"` / `"四十二"`).
2. **Production Noisy ASR Logs (2k–5k anonymized turns)**: Sampled from live Deepgram / Gladia transcripts containing homophones, disfluencies, code-switching, and missing punctuation—focusing on hard false-interruption and premature-cut failures.
3. **ZH & Code-Switched Short Interruption Contrast Pairs (2k–3k per class)**: Bridges the English/Japanese skew in public backchannel corpora by contrasting 1–3 char continuers (`"嗯嗯/对/好的/行"`) against brief flat interruptions (`"不对/等等/停下/换一个"`) conditioned on `agent_text`.

## 4. LLM API Labeling, Fine-Tuning & Quantization Recipe

1. **LLM API Offline Labeling & Soft-Label Scoring**:
   - Score both EOU and Backchannel training examples by calling an **OpenAI-compatible LLM API** (preferring Apache-2.0 / MIT open-weights models such as Qwen2.5/Qwen3 or DeepSeek) on `[agent_text, user_text]` classification prompts—extracting first-token logprobs (`Y`/`N` or `1`/`0`) where supported to obtain continuous soft probabilities $p_{\text{llm}}$, or structured JSON labels + confidence scores.
   - Train the EOU head with `α · KL(p_student || p_llm) + (1 - α) · BCE(y)` (or calibrated `BCE` when using hard labels) and the Backchannel head with recall-weighted `BCE` to protect genuine interruption recall.
2. **Anti-Shortcut Preprocessing Alignment**:
   - EOU branch enforces identical train/serve normalization: **NFKC + lowercase + strip all punctuation**, preventing shortcut reliance on ASR periods.
   - Backchannel branch retains `?`/`!` while randomly dropping punctuation on 30% of training samples so unpunctuated brief interruptions are still caught semantically.
3. **INT8 Quantization & Calibration**:
   - Export ONNX (`model_q8.onnx` + `tokenizer.json` + `languages.json`) with row-wise INT8 vocabulary embeddings and QAT / static-calibrated INT8 linear layers.
   - Re-calibrate per-language thresholds in `languages.json` on the validation split so output probabilities align cleanly with `fuse_eou_probs`.

## 5. Iteration Milestones & Exit Gates

| Slice | Deliverable | Verified Outcome | Status |
| :--- | :--- | :--- | :--- |
| **Slice 6.1** | `HybridEOUPredictor` confidence short-circuit gating (`INFER_TEXT_EOU_SKIP_LOW/HIGH` + trailing-digit bypass) & `ONNXBackchannelClassifier` gray-zone pre-filter | Unit tests pass; G1/G2 verdicts preserved | **Completed** |
| **Slice 6.2** | Offline data pipeline & LLM soft-labeling scripts (SwDA + RAMC + KdConv + CrossWOZ `43,386` + 5 long-tail synth suites `8,194` + `deepseek-v4.1-flash` 1,000 hard-boundary soft labels, 907 merged) | **51,580** balanced examples (`train=46,207 / val=5,373`), **0 leaks** vs. 7,381 held-out benchmark index | **Completed** |
| **Slice 6.3** | Dual-head `granite-embedding-97m-multilingual-r2` v2 fine-tuning (`context_drop_prob=0.35`, `label_smoothing=0.03`, Macro-F1 calibration), INT8 ONNX export & `UnifiedSemanticONNXAdapter` | INT8 **`93.45 MB`** (PASS `<= 100 MB`); 2-thread CPU P95 **`3.41 ms`** (PASS `<= 25 ms`); isolated RSS **`577.0 MB`** (`-36.3%` vs. `905.3 MB` legacy; vocab pruning optional for `<= 200 MB`) | **Completed** |
| **Slice 6.4** | Full 4-benchmark eval (12,905 items), LiveKit `v0.4.1-intl` baseline comparison, live `.env` (`UNIFIED_SEMANTIC_MODEL_DIR=/models/unified-semantic`) wiring & worker verification | `sid-bench en 94.7% / zh 87.1%`, `wait_interrupt 95.0%`, `ten_eou 86.5%`, `swda_eou 80.4%`; Hybrid EOU semantic veto & contextual BC minimal pairs verified live; 8C16G load test pending Linux host run | **Completed (v2 wired in `.env`)** |
