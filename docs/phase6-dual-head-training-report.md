# Phase 6 Dual-Head Semantic Model (EOU + Backchannel) Training, Diagnostics & Iteration Report

> **Design Plan**: [`docs/phase6-compact-eou-backchannel-plan.md`](./phase6-compact-eou-backchannel-plan.md)  
> **Output Bundle**: `models/unified-semantic/` (`model_q8.onnx`, `tokenizer.json`, `languages.json`, `export_report.json`)  
> **Hardware**: Apple M4 (10-core CPU / 10-core Metal GPU / 16 GB unified memory), `.venv-phase6` (Python 3.13.5, PyTorch 2.16.0, Transformers 5.27.1, ONNX Runtime 1.32.0)

---

## 1. Objective & Release Gates

Prior to Phase 6, VoxFlow relied on an autoregressive ~400 MB turn detector (LiveKit Turn Detector / Qwen-0.5B) for EOU while lacking a unified lightweight semantic classifier for backchannel vs. genuine interruption. Phase 6 trains **one compact multilingual bidirectional encoder** with two linear heads sharing a single forward pass:

- `eou_logits`: turn-completion probability (`1 = complete`, `0 = mid-turn pause, hold`)
- `bc_logits`: backchannel probability during agent speech (`1 = passive continuer`, `0 = genuine barge-in, stop agent`)

Target release gates:
1. **Artifact size**: INT8 ONNX `<= 100 MB`
2. **CPU latency**: 2-thread CPU P95 `<= 25 ms`
3. **Worker memory**: isolated single-worker RSS `<= 200 MB`
4. **Zero leakage**: strict deduplication against all 4 held-out benchmarks (`eot-bench`, `ten-turn`, `sid-bench`, `semantic-turn-taking`)

---

## 2. Backbone Selection & Precision Fix

- **Selected backbone**: `ibm-granite/granite-embedding-97m-multilingual-r2` (ModernBERT, `hidden_size=384`, `vocab_size=180,000`). Its FP32 ONNX graph is `372.02 MB` and dynamically quantizes to **`93.45 MB`** INT8—passing the `<= 100 MB` gate without vocabulary pruning.
- **Offline caching**: Downloaded locally to `models/hf-granite-97m-r2/` with `HF_HUB_DISABLE_XET=1` so all training and export runs are 100% offline and reproducible.
- **Dtype mismatch fix**: The backbone config defaults to `bfloat16`, which initially triggered `RuntimeError: mat1 and mat2 must have the same dtype, but got BFloat16 and Float` against the `float32` linear heads. Explicitly casting `AutoModel.from_pretrained(backbone_name).float()` in `scripts/phase6/train_dual_head.py` resolves both MPS/CPU training stability and FP32 ONNX export compatibility.

---

## 3. Dataset Construction, Soft Distillation & Anti-Leakage Guard

The v2 dataset `data/phase6/train_all.jsonl` contains **51,580** samples (`train = 46,207`, `val = 5,373`), filtered against a **7,381-entry** held-out benchmark forbidden index (`0` leaks).

### 3.1 Open Corpora (43,386 samples, 295 leaks dropped)
- **SwDA (15,673)**: English phone conversations for `bc en-US` (continuer `b` vs. interruption) and `eou en-US` (complete turns vs. `%` abandoned turns and prefixes).
- **MagicData-RAMC (13,904)**: Chinese conversational speech with overlapping backchannels (`ramc_overlap_bc`), overlapping interruptions (`ramc_overlap_interrupt`), real mid-turn pauses (`ramc_hold_pause`), and complete turns.
- **KdConv (7,920)** & **CrossWOZ (5,889)**: Multi-turn Chinese chat and task-oriented dialogues (complete turns + prefix truncations).

### 3.2 Targeted Long-Tail Gap-Fill (`scripts/phase6/synth_data.py`, 8,194 unique merged, 26 collisions dropped)
1. **`synth_dictation` (3,000)**: Mid-turn pauses vs. completed readouts for phone numbers, verification codes, order IDs, emails, addresses, card tails, and dates (`zh-CN`, `en-US`, `zh-en`). Prompts are strictly keyed by `[lang][kind]` after soft-label auditing caught cross-kind prompt mismatches.
2. **`synth_bc_contrast` (1,082)**: Short control-command escapes (`"stop"`, `"wait"`, `"停一下"`, `"换一个"` -> `bc=0`) vs. passive continuers (`bc=1`), with 30% punctuation stripping.
3. **`synth_bc_contextual` (1,138)**: Minimal pairs where the exact same short token (`"好"`, `"对"`, `"okay"`) flips label depending on `agent_text` (statement -> `bc=1`, confirmation question -> `bc=0`).
4. **`synth_cs_eou` (600)**: Bilingual `zh-en` code-switching developer/support EOU pairs.
5. **`synth_streaming_eou` (v2 addition, 2,374)**: Multi-clause spoken-word number dictation prefixes (`"Yeah, sure. My phone number is six one nine..."` -> `0`) vs. complete sequences (`1`), plus context-free short complete replies (`"Yes."`, `"That is it."`) vs. incomplete openers (`"Yes, I would"`).

### 3.3 Hard-Boundary LLM Soft Labeling (1,000 scored, 907 merged)
- Scored 1,000 hard-boundary samples via `deepseek-v4.1-flash` using `scripts/phase6/label_llm_api.py` in `batch-json` mode (`--batch-size 10 --max-tokens 4096 --preserve-label`, handling reasoning-token output cleanly without overwriting gold labels).
- Resumed 16 initial timeouts to reach `1000/1000` (`failed=0`) and merged `907` matching IDs with `soft_prob` into `data/phase6/train_all.jsonl`.

---

## 4. Architecture & Training Design Decisions

Defined in `scripts/phase6/train_dual_head.py`:

- **Dual-head pooling**: Attention-mask Mean Pooling over Granite-97M `last_hidden_state` -> `Dropout(0.1)` -> `eou_head(384->1)` and `bc_head(384->1)`.
- **Serve-time text alignment**:
  - EOU: NFKC + lowercase + punctuation-stripped `agent[-200:] [SEP] user` (`max_len=128`), matching `UnifiedSemanticONNXAdapter.predict_text`.
  - BC: Punctuation-preserving `agent[-120:] [SEP] user` (`max_len=64`), matching `UnifiedSemanticONNXAdapter.classify`, with `bc_punct_drop_prob=0.30` during training.
- **Context dropout (`context_drop_prob=0.35`, v2)**: Randomly drops `agent_text` on EOU and non-contextual BC samples (explicitly preserving `synth_bc_contextual`) so context-free turns remain in-distribution.
- **Masked multi-task loss**:
  - EOU blends `0.5 * BCE(logits, soft_prob) + 0.5 * BCE(logits, y_smooth)` when `soft_prob` is present, with `label_smoothing=0.03` on hard labels.
  - BC applies `bc_interrupt_weight=1.5` to `label=0` (interruption) so genuine barge-ins are strongly prioritized over passive backchannels.
- **Optimization & calibration**: `AdamW` (`lr=3e-5`, `weight_decay=0.01`), 10% linear warmup + cosine decay, `grad_clip=1.0`, 3 epochs on Apple M4 MPS GPU (`--device mps`). Best checkpoint selected by `0.5 * eou_f1 + 0.5 * (0.5 * bc_f1 + 0.5 * bc_interrupt_recall)`. Per-language EOU thresholds (`languages.json`) are calibrated via Macro-F1 within `[0.35, 0.65]` (`en=0.43`, `zh=0.55`, `zh-en=0.50`).

---

## 5. v1 -> Root-Cause Diagnostics -> v2 Iteration

Zero-retraining diagnostics on v1 proved three actionable findings:
1. **ONNX export & INT8 quantization were healthy**: PyTorch FP32 vs. INT8 ONNX ROC-AUC matched closely across subsets (`ten-turn eou`: `0.9320` vs. `0.9348`), ruling out export corruption.
2. **Over-conservative v1 thresholds (`en=0.84 / zh=0.88`)**: Merely resetting thresholds to `0.50` lifted `ten-turn eou` from `69.16%` to `80.62%` (`AUC=0.8951`).
3. **Empty `agent_text` distribution shift**: `bc zh` training had `8,135` context-bearing rows vs. `0` empty-context rows. Supplying a neutral `agent_text` on `sid-bench zh` jumped accuracy from `57.00%` to `93.25%` (`+36.25%`).

### Full 4-Benchmark Comparison (12,905 items)

| Benchmark / Subset | Task | N | v1 Acc / Macro-F1 | v2 Acc / Macro-F1 | Macro-F1 Delta |
| :--- | :--- | ---: | :--- | :--- | :--- |
| `sid-bench en` | BC | 1,600 | 0.8925 / 0.8708 | **0.9469 / 0.9363** | **+6.55%** |
| `sid-bench zh` | BC | 1,600 | 0.7500 / 0.6917 | **0.8712 / 0.8443** | **+15.26%** |
| `semantic-turn-taking swda_bc` | BC | 835 | 0.9605 / 0.4899 | **0.9629 / 0.4905** | +0.06% |
| `semantic-turn-taking synthetic_bc` | BC | 24 | 1.0000 / 1.0000 | **1.0000 / 1.0000** | 0.00% |
| `ten-turn wait_interrupt` | BC | 200 | 0.9600 / 0.4898 | **0.9500 / 0.4872** | -0.26% |
| `ten-turn eou` | EOU | 934 | 0.6916 / 0.6818 | **0.7912 / 0.7912** | **+10.94%** |
| `semantic-turn-taking ten_eou` | EOU | 428 | 0.7897 / 0.7893 | **0.8645 / 0.8570** | **+6.77%** |
| `semantic-turn-taking swda_eou` | EOU | 2,688 | 0.6830 / 0.5419 | **0.8043 / 0.6346** | **+9.27%** |
| `semantic-turn-taking synthetic_eou` | EOU | 36 | 0.8611 / 0.8403 | 0.8333 / 0.7923 | -4.80% |
| `eot-bench en` | EOU | 3,483 | 0.4298 / 0.4297 | **0.5016 / 0.4876** | **+5.79%** |
| `eot-bench zh` | EOU | 1,077 | 0.5822 / 0.5442 | **0.5710 / 0.5607** | **+1.65%** |

- **Gate summary**: INT8 size **`93.45 MB`** (`<= 100 MB`), 2-thread CPU latency P50 **`2.91 ms`** / P95 **`3.41 ms`** (`<= 25 ms`), `max_eou_prob_diff` reduced from `0.1347` to **`0.0922`**.
- **`eot-bench` ceiling**: Many streaming negative cuts in `eot-bench` are already grammatically complete in text and depend on acoustic prosody; VoxFlow fuses this semantic model with Smart-Turn audio prosody and Silero VAD in production.

---

## 6. Slice 6.4 Live Integration, Baseline Comparison & RSS Breakdown

### 6.1 Live Integration & Worker Verification
- **`.env` wiring**: Enabled `UNIFIED_SEMANTIC_MODEL_DIR=/models/unified-semantic` (already passed through `docker-compose.yml` and `.env.example`).
- **`inference-worker` verification**: Verified `build_worker_models(workers=1)` with `INFER_BACKEND=auto`, `UNIFIED_SEMANTIC_MODEL_DIR=models/unified-semantic`, and `SMART_TURN_MODEL_PATH=models/smart-turn-v3.2-cpu.onnx`. Confirmed live loading of `HybridEOUPredictor` (`voxflow-hybrid-eou`) + `UnifiedSemanticONNXAdapter` (`voxflow-unified-semantic-onnx`):
  - **Hybrid EOU semantic veto**: Complete English turn → `fused=0.8782` (`audio=0.9870`, `text=0.7325`); incomplete Chinese dictation (`"我的手机号是一三八"`) → `fused=0.2500` (`audio=0.9870`, `text=0.0050`), confirming high-`audio_prob` semantic veto remains active.
  - **Contextual BC & control-command escape**: Agent statement + `"好"` → `BC=True (0.980)`; agent confirmation question + `"好"` → `BC=False (0.984, interruption)`; control command `"停一下"` → `BC=False (0.996, interruption)`.

### 6.2 Full Like-for-Like Comparison Against LiveKit `turn-detector-v0.4.1-intl` Baseline (12,905 items)
Measured on the same machine with full evaluation (no `--max-per-subset` cap) across all 12,905 items (`out/phase6-eval-legacy-full.json`, `out/phase6-eval-unified-fixed-trunc.json`, `out/phase6-eval-unified-granite97m-v3.json`, `out/phase6-eval-unified-granite97m-v4.json`):

| Metric / Subset | Task | N | Legacy (`turn-detector-v0.4.1-intl` + Heuristic BC) | Phase 6 v3 (zero-leak) | Phase 6 v4 (short-turn + SGD/MWOZ + T-cal) |
| :--- | :--- | ---: | :--- | :--- | :--- |
| **ONNX Artifact Size** | All | — | `378 MB` (EOU only) | `93.45 MB` (EOU + BC) | **`93.68 MB`** (EOU + BC) |
| **Eval Peak RSS** | All | 12,905 | `1166.0 MB` (worker `905.3 MB`) | `748.6 MB` | **`738.8 MB`** |
| **Eval Latency (P50 / P95)** | All | 12,905 | `9.55 ms / 34.2 ms` | `1.78 ms / 4.94 ms` | **`1.96 ms / 6.20 ms`** |
| `ten-turn eou` | EOU | 934 | **0.8683 / 0.8664** | 0.8383 / 0.8349 | 0.8201 / 0.8200 |
| `semantic-turn-taking ten_eou` | EOU | 428 | **0.9650 / 0.9645** | 0.9065 / 0.9035 | **0.9229 / 0.9224** |
| `semantic-turn-taking swda_eou` | EOU | 2,688 | **0.7604 / 0.5835** | 0.7407 / 0.5824 *(0 leaks)* | **0.7519 / 0.5802** *(0 leaks)* |
| `semantic-turn-taking synthetic_eou` | EOU | 36 | **0.9444 / 0.9398** | 0.8889 / 0.8691 | 0.8611 / 0.8519 |
| `eot-bench en` | EOU | 3,483 | **0.7327 / 0.7235** | 0.4777 / 0.4689 | **0.6164 / 0.6085** *(+13.96% F1 vs v3)* |
| `eot-bench zh` | EOU | 1,077 | 0.5422 / 0.5410 | 0.5246 / 0.5218 | **0.5896 / 0.5785** *(beats Legacy)* |
| `sid-bench en` | BC | 1,600 | 0.8850 / 0.8522 | 0.9350 / 0.9209 | **0.9387 / 0.9268** |
| `sid-bench zh` | BC | 1,600 | 0.8400 / 0.7830 | 0.8781 / 0.8534 | **0.9019 / 0.8874** |
| `semantic-turn-taking swda_bc` | BC | 835 | **0.9701 / 0.4924** | 0.9593 / 0.4896 | 0.9581 / 0.4893 |
| `semantic-turn-taking synthetic_bc` | BC | 24 | 0.9583 / 0.9583 | 0.9583 / 0.9583 | **1.0000 / 1.0000** |
| `ten-turn wait_interrupt` | BC | 200 | 0.8250 / 0.4521 | **0.9700 / 0.4924** | 0.9550 / 0.4885 |

### 6.3 v3 -> v4 Model-Side Iteration & G1 End-to-End Held-Out Gate (`eot-bench-test-70`, 1,462 files)
- **v3 dataset & training updates**:
  - Added `eval/datasets/semantic-turn-taking` (parquet + `conversation` `User:` turns) to `DEFAULT_EVAL_BENCH_DIRS`, expanding the anti-leakage `forbidden_index` from `7,381` to **`10,427`** and filtering `851` open-corpus leaks (vs. `295` in v2). Final `data/phase6/train_all.jsonl` had `51,055` clean samples (`0` leaks).
  - Aligned both training (`scripts/phase6/train_dual_head.py`) and serving (`inference-worker/server.py`) to reserve token budget for `[SEP] + user_text` while left-trimming `agent_text` (`eou_max_len=128`, `bc_max_len=64`).
- **v4 model-side upgrades (zero runtime heuristics, `skip_high=1.0`)**:
  - Expanded open corpora with **Google DSTC8 SGD** and **MultiWOZ 2.2** plus unlocked short complete turns (`1-24` words SwDA, `>= 2` chars ZH) with length-balanced sampling and `2,000` short-utterance EOU contrast pairs -> **`70,339`** clean samples (`0` leaks against `10,427` forbidden index).
  - Enabled `attn_implementation="eager"` on Granite-97M load, validation NLL temperature scaling (`eou_temperature=1.3096`, reducing val ECE from `0.0413` to `0.0237`, fixed `languages.json` thresholds at `0.50`), fused `1/T` into `eou_head` before export, and upgraded ONNX INT8 quantization to `per_channel=True, reduce_range=False` excluding `/eou_head/Gemm` and `/bc_head/Gemm` (`max_eou_prob_diff` dropped from `0.18712` to `0.12689`; 2-thread CPU P50 `2.63 ms`, P95 `2.91 ms`, size `93.68 MB`).
- **G1 held-out replay gate (`cmd/replay` + `cmd/calibrate`, `eval/configs/dynamic_prob_hybrid_recalibrated.json`, `-ann-asr -require-text`)**:

| Arm | PIR (audio) | PIR Rel Reduction vs Fixed-500 | Response Gap P50 (Delta vs 425 ms) | Response Gap P95 | Excess Wait P50 / P95 | G1 Verdict |
| :--- | ---: | ---: | :--- | ---: | :--- | :--- |
| `baseline-fixed500` | `0.398` | — | `425 ms` (`0 ms`) | — | — | Baseline |
| Audio-Only (`Smart Turn v3.2`) | `0.122` | `-69.5%` | `337 ms` (`-88 ms`) | `1609 ms` | `12 ms / 1284 ms` | **PASS** |
| Legacy Hybrid (`turn-detector-v0.4.1-intl` + Smart Turn) | `0.117` | `-70.6%` | `389 ms` (`-36 ms`) | `1481 ms` | `64 ms / 1156 ms` | **PASS** |
| Unified v3 Hybrid (clean runtime, `skip_high=1.0`) | `0.134` | `-66.4%` | `721 ms` (`+296 ms`) | `1325 ms` | `396 ms / 1000 ms` | **FAIL** (`+296 ms > +100 ms`) |
| *Experiment (reverted):* Unified v3 + `skip_high=0.85` + spoken-digit guard | `0.154` | `-61.4%` | `329 ms` (`-96 ms`) | `1321 ms` | `4 ms / 996 ms` | *PASS (reverted — heuristic)* |
| Unified v4 Hybrid (clean runtime, `skip_high=1.0`, Legacy `p_hi=0.92` config) | **`0.110`** | **`-72.3%`** *(best)* | `585 ms` (`+160 ms`) | `1353 ms` | `260 ms / 1028 ms` | **FAIL** (`+160 ms > +100 ms`) |
| **Unified v4 Hybrid (clean runtime, `skip_high=1.0`, dev-calibrated `dynamic_prob_unified_v4.json`: `p_hi=0.86, p_lo=0.55`)** | **`0.125`** | **`-68.7%`** | **`393 ms`** (`-32 ms`) | **`1325 ms`** *(best P95)* | **`68 ms / 1000 ms`** | **PASS** |

- **v4 G1 dev-split calibration & held-out verification**:
  - The short-utterance length bias is **fully resolved**: English short-turn (`<= 4` words) false-veto rate (`prob <= 0.30`) fell from `32.5%` (`197/607`) in v3 to **`7.7%` (`47/607`)** in v4—lower than Legacy (`8.6%`, `52/607`)—cutting English `commit_lat P50` by `208 ms` (`816 ms -> 608 ms`).
  - Because v4 fuses `eou_temperature=1.3096` (`ECE=0.0237`), its calibrated probability scale maps Legacy's uncalibrated `(p_hi=0.92, p_lo=0.60)` to `(0.866, 0.577)` under `sigmoid(logit / T)`. A 5-point sweep strictly on the dev split (`out/splits/eot_dev.json`, 626 files, `baseline-fixed500` PIR `0.4603`, Gap P50 `425 ms`) passed G1 at every point and selected `(p_hi=0.86, p_lo=0.55)` (`dev PIR=0.1700 / -63.1%`, `Gap P50=401 ms / -24 ms`, `Gap P95=1325 ms`, `NoResp=24`)—saved to `eval/configs/dynamic_prob_unified_v4.json` (keeping `w_min_ms=300, w_max_ms=1350` unchanged).
  - Evaluated once on the untouched held-out test split (`out/splits/eot_test.json`, 1,462 files), `dynamic_prob_unified_v4.json` **passed G1 cleanly** (`PIR=0.125 / -68.7%`, `Gap P50=393 ms / -32 ms`, `Gap P95=1325 ms`, `Excess Wait P50/P95=68/1000 ms`)—matching Legacy's median latency (`393 ms` vs `389 ms`) while beating Legacy's P95 by **`156 ms`** (`1325 ms` vs `1481 ms`) with zero runtime heuristics.

### 6.4 RSS Breakdown & `<= 200 MB` Gate Note
- Isolated worker RSS (`577.0 MB`) breaks down into: **Python base `51.8 MB` + 180K-vocab `tokenizer.json` (`24 MB` on disk → `291.0 MB` resident) + ONNX Runtime session `223.7 MB`**.
- While already **328 MB (-36.3%) lower** than the legacy 0.5B baseline (`905.3 MB`), reaching `<= 200 MB` per worker would require pruning the 180K multilingual vocabulary down to active target languages (cutting both tokenizer memory and embedding weight footprint by 60%+).

---

## 7. Reproducible Commands

```bash
cd /Users/joshchen/Desktop/github-project/voxflow

.venv-phase6/bin/python scripts/phase6/ingest_open_corpora.py \
  --out data/phase6/open_corpora.jsonl \
  --swda-zip data/phase6/raw_open/swda_repo/swda.zip \
  --kdconv-dir data/phase6/raw_open/kdconv_repo/data \
  --ramc-txt-dir data/phase6/raw_open/magicdata_ramc/MDT2021S003/TXT \
  --crosswoz-zip data/phase6/raw_open/crosswoz_repo/data.zip

.venv-phase6/bin/python scripts/phase6/synth_data.py \
  --out data/phase6/synth_gapfill.jsonl \
  --merge-with data/phase6/open_corpora.jsonl \
  --merged-out data/phase6/train_all.jsonl \
  --summary-out data/phase6/dataset_summary.json

.venv-phase6/bin/python scripts/phase6/train_dual_head.py \
  --data data/phase6/train_all.jsonl \
  --out-dir out/phase6-granite97m-v3-ckpt \
  --backbone models/hf-granite-97m-r2 \
  --epochs 3 --batch-size 32 --eval-batch-size 64 \
  --context-drop-prob 0.35 --label-smoothing 0.03 --device mps

.venv-phase6/bin/python scripts/phase6/export_onnx_int8.py \
  --ckpt-dir out/phase6-granite97m-v3-ckpt \
  --out-dir models/unified-semantic \
  --bench-runs 100 --intra-threads 2

.venv-phase6/bin/python scripts/phase6/eval_benchmarks.py \
  --backend unified-onnx \
  --model-dir models/unified-semantic \
  --out-json out/phase6-eval-unified-granite97m-v3.json
```
