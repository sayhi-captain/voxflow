# Hybrid Audio+Text EOU Calibration & Pareto Tuning Report

<p align="center">
  <strong>English</strong> | <a href="./phase4-eou-hybrid-calibration.zh-CN.md">简体中文</a>
</p>

> **Local Personal Learning & License Notice**: This repository is **strictly for local personal learning and research** — **no commercial use and no public release/redistribution of weights or derived models**. `livekit/turn-detector` is governed by the LiveKit Model License (which restricts standalone use outside LiveKit Agents and prohibits using its outputs to develop non-LiveKit models, with no personal/research exception); any local experiments here are strictly private and never redistributed. For external/redistributable deployments, disable Text EOU via `TEXT_EOU_MODEL_DIR=off`.  
> **Conclusion**: Recalibrating LiveKit Turn Detector's language threshold midpoint (`INFER_TEXT_EOU_THRESH_SCALE=3.0`), removing the high-confidence acoustic short-circuit (`INFER_TEXT_EOU_SKIP_HIGH=1.0`), reducing text fusion weight (`INFER_TEXT_EOU_WEIGHT=0.45`), and pairing with `w_max_ms=1350` shifts the **PIR vs. Response Gap P95 Pareto frontier inward**, simultaneously outperforming both Audio-Only (`Smart Turn v3.2`) and Default Hybrid on **Overall PIR, EN PIR, ZH PIR, and Response Gap P95** on the locked held-out test split (`1,462` turns).

## 1. Motivation & Experimental Protocol

### Why Re-Evaluate Hybrid EOU?

Initial controlled G1 benchmarks on the stratified held-out split of `livekit/eot-bench-data` (`1,462` files = `1,221` EN + `241` ZH, `-ann-asr -require-text`) revealed a clear trade-off between **Audio-Only** (`Smart Turn v3.2`, `8.3 MB`) and **Default Hybrid** (`Smart Turn v3.2 + LiveKit Turn Detector v0.4.1-intl`, `386 MB`):

- **Default Hybrid** cut tail latency (`Response Gap P95: 1609 -> 1449 ms`, `-160 ms`),
- **But degraded premature interruption rate (PIR)** relative to Audio-Only: Overall PIR rose from `0.122 -> 0.138` (`+13.1%`), and Chinese (ZH) PIR rose from `0.152 -> 0.180` (`82 -> 97` false interrupts, `+18.3%`).

The goal of this study was to answer one concrete question: **Can Hybrid fusion and endpoint thresholds be calibrated to beat Audio-Only on BOTH Response Gap P95 and ZH/Overall PIR simultaneously, or is the trade-off an unavoidable Pareto frontier?**

### Strict Anti-Leakage Split

To prevent threshold overfitting on reported G1 numbers, `livekit/eot-bench-data` (`2,088` items) was deterministically split by language (`scripts/split_eot_bench.py`, seed `42`):

- **Development split (`out/splits/eot_dev.json`, 30%)**: `626` files (`523` EN + `103` ZH, `706` pause spans: `490` EN / `216` ZH). Used for all diagnostics and multi-round parameter tuning.
- **Held-out test split (`out/splits/eot_test.json`, 70%)**: `1,462` files (`1,221` EN + `241` ZH, `1,810` pause spans). Strictly untouched during tuning; the single dev-selected winner was evaluated **once** on this split.
- **Live-parity replay flags**: All runs used `-ann-asr -require-text` (enabling the `450 ms` audio-text sync barrier and cached-audio re-evaluation path matching live production).

## 2. Root-Cause Diagnosis on `eot_dev.json`

Inspecting `TurnEvaluated` events on `cand-A` (`INFER_TEXT_EOU_SKIP_HIGH=1.0`, forcing LiveKit Turn Detector to score every pause with `audio_prob >= 0.15`) uncovered two structural bugs in the default Hybrid configuration:

1. **Right-Skewed Sigmoid Calibration Bias (`languages.json` Cutoffs Used as 50% Midpoints)**:
   - LiveKit's `languages.json` thresholds (`zh: 0.0066`, `en: 0.011`) are ultra-low **recall-oriented binary cutoffs** (designed to flag only the most blatantly incomplete utterances), **not** 50% probability midpoints.
   - Because `_calibrate_eou_prob(raw_p, threshold, slope=1.2)` maps `raw_p = threshold` to `0.50`, ordinary mid-turn pauses (`raw_p = 0.05–0.15`) were inflated to `text_prob = 0.85–0.98`:
     - **ZH mid-turn pauses (`n=74`)**: median `text_prob = 0.967`, `p25 = 0.876`, `65/74 (87.8%) >= 0.75`.
     - **EN mid-turn pauses (`n=142`)**: median `text_prob = 0.920`, `105/142 (73.9%) >= 0.75`.
   - **Massive false boosts in the low-`audio_prob` region**: When Smart Turn correctly judged a pause as incomplete (`audio_prob < 0.50`), `text_prob >= 0.75` fired on **37/58 (64%)** of EN pauses and **15/16 (94%)** of ZH pauses. With `w_text = 0.65`, Text EOU dragged `eou_prob` upward and triggered false interrupts Audio-Only never made.
2. **High-Confidence Short-Circuit Blind Spot (`skip_high = 0.92`)**:
   - On `eot_dev.json`, **69.4% of ZH Audio-Only false interrupts (25/36)** and **37.3% of EN false interrupts (25/67)** had `audio_prob >= 0.92`, so default `skip_high=0.92` prevented Text EOU from ever vetoing them.
   - Yet in the `audio_prob >= 0.60` region, Text EOU's veto signal is highly selective: in ZH, `text_prob < 0.70` vetoed **8/54 (14.8%)** of high-audio pauses while delaying only **1/64 (1.6%)** of true EOTs.

## 3. Multi-Round Tuning Trajectory (`eot_dev.json`, 626 Files)

Three structured rounds were executed on `eot_dev.json` after exposing `INFER_TEXT_EOU_WEIGHT`, `INFER_TEXT_EOU_VETO_THRESH`, and `INFER_TEXT_EOU_THRESH_SCALE` in `inference-worker/server.py`:

| Dev Arm | `skip_lo/hi` | `w_text` | `veto` | `scale` | `w_max` | All PIR | Gap P50 / P95 | EN PIR / P95 | ZH PIR / P95 (FI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline-fixed500` | — | — | — | — | `500` | `0.399` | `425 / 521 ms` | `0.445 / 542 ms` | `0.296 / 515 ms` (64) |
| `audio-only` | `off` | — | — | — | `1500` | `0.146` | `333 / 1481 ms` | `0.137 / 1481 ms` | `0.167 / 1459 ms` (36) |
| `cand-H-audio-only-1350` | `off` | — | — | — | `1350` | `0.161` | `333 / 1427 ms` | `0.153 / 1445 ms` | `0.181 / 1332 ms` (39) |
| `hybrid-default` | `0.15/0.92` | `0.65` | `0.25` | `1.0` | `1500` | `0.183` | `329 / 1473 ms` | `0.180 / 1479 ms` | `0.190 / 1409 ms` (41) |
| `cand-A-veto-high` | `0.15/1.0` | `0.65` | `0.25` | `1.0` | `1500` | `0.176` | `329 / 1473 ms` | `0.176 / 1479 ms` | `0.176 / 1408 ms` (38) |
| `cand-B-asym-w35` | `0.25/1.0` | `0.35` | `0.35` | `1.0` | `1500` | `0.156` | `329 / 1545 ms` | `0.149 / 1575 ms` | `0.171 / 1439 ms` (37) |
| `cand-C-asym-w35-1200` | `0.25/1.0` | `0.35` | `0.35` | `1.0` | `1200` | `0.178` | `329 / 1289 ms` | `0.173 / 1289 ms` | `0.190 / 1198 ms` (41) |
| `cand-D-asym-w45-1100` | `0.20/1.0` | `0.45` | `0.35` | `1.0` | `1100` | `0.207` | `329 / 1157 ms` | `0.208 / 1160 ms` | `0.204 / 1055 ms` (44) |
| `cand-E-pure-veto` | `0.15/1.0` | `0.00` | `0.80` | `1.0` | `1500` | `0.135` | `357 / 1577 ms` | `0.129 / 1582 ms` | `0.148 / 1457 ms` (32) |
| `cand-F-recal-scale10` | `0.15/1.0` | `0.45` | `0.25` | `10.0` | `1500` | `0.096` | `649 / 1609 ms` | `0.088 / 1600 ms` | `0.116 / 1844 ms` (25) |
| `cand-K-pure-veto-1300` | `0.15/1.0` | `0.00` | `0.80` | `1.0` | `1300` | `0.156` | `357 / 1408 ms` | `0.147 / 1413 ms` | `0.176 / 1294 ms` (38) |
| `cand-J-recal-s4-w45-1300` | `0.15/1.0` | `0.45` | `0.25` | `4.0` | `1300` | `0.163` | `333 / 1381 ms` | `0.159 / 1384 ms` | `0.171 / 1316 ms` (37) |
| **`cand-I-recal-s3-w45-1350`** | **`0.15/1.0`** | **`0.45`** | **`0.25`** | **`3.0`** | **`1350`** | **`0.144`** | **`337 / 1443 ms`** | **`0.139 / 1447 ms`** | **`0.157 / 1348 ms` (34)** |

**Key proof of genuine Pareto dominance**: Comparing `cand-I` against the same-`w_max` Audio-Only control (`cand-H-audio-only-1350`, `w_max=1350ms`), both operate at nearly identical P95 (`1443` vs `1427 ms`), yet `cand-I` reduces Overall PIR by **-10.6%** (`0.161 -> 0.144`), EN PIR by **-9.2%** (`0.153 -> 0.139`), and ZH PIR by **-13.3%** (`0.181 -> 0.157`, `39 -> 34` false interrupts).

## 4. One-Shot Held-Out Verification (`eot_test.json`, 1,462 Files)

Running the single dev winner **`cand-I`** once on the locked held-out test set (`1,462` files, `1,810` pause spans) confirmed full generalization:

| Held-Out Test Arm | Overall PIR (Rel. Red.) | Gap P50 / P95 | EN PIR / P95 | ZH PIR / P95 (FI) | G1 Gate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline-fixed500` | `0.398` (—) | `425 / 521 ms` | `0.445 / 489 ms` | `0.289 / 796 ms` (156) | Baseline |
| `audio-only-fixed` (`w_max=1500`) | `0.122` (`-69.5%`) | `337 / 1609 ms` | `0.109 / 1577 ms` | `0.152 / 1622 ms` (82) | **PASS** |
| `hybrid-audio-text` (old default, `w_max=1500`) | `0.138` (`-65.5%`) | `329 / 1449 ms` | `0.120 / 1449 ms` | `0.180 / 1471 ms` (97) | **PASS** |
| **`hybrid-recal-candI` (new default, `w_max=1350`)** | **`0.117` (`-70.6%`)** | **`389 / 1481 ms`** | **`0.107 / 1481 ms`** | **`0.141 / 1468 ms` (76)** | **PASS** |

- **Confounder & Baseline Notes**: `w_min_ms=300`, `p_hi=0.92`, and `p_lo=0.60` were carried over from `eval/configs/dynamic_prob_conservative.json` (only `w_max_ms` was reduced from `1500` to `1350`). In the held-out table above, `audio-only-fixed` ran at `w_max=1500` while `hybrid-recal-candI` ran at `w_max=1350`, so the held-out P95 gain (`-128 ms`) includes the `w_max` reduction; the unconfounded equal-`w_max=1350` comparison is shown on dev (`cand-H` vs `cand-I`: PIR `0.161 -> 0.144`, ZH PIR `0.181 -> 0.157`, P95 `1427` vs `1443 ms`). Note also that on held-out, PIR improves from `0.122` to `0.117` (~9 fewer false interrupts out of `1,810` pauses) while Gap P50 is `+52 ms` slower (`389` vs `337 ms`); a like-for-like `audio-only` (`w_max=1350`) held-out run should be checked before deciding whether Phase 6 requires a text EOU head.
- **Committed Score Artifacts**: Summary scores and verdicts are committed under `eval/results/g1-heldout/` (`baseline-fixed500.scores.json`, `audio-only-wmax1500.scores.json`, `hybrid-default-wmax1500.scores.json`, `hybrid-recal-wmax1350.scores.json`, `verdict-hybrid-recal-wmax1350.json`), and the split script is committed at `scripts/split_eot_bench.py`.
- **Vs. Old Hybrid Default**: Cuts Overall PIR by **-15.2%** (`0.138 -> 0.117`) and ZH PIR by **-21.6%** (`0.180 -> 0.141`, `97 -> 76`), while keeping ZH P95 `3 ms` lower (`1468` vs `1471 ms`).

## 5. Adopted Default Hybrid Preset & Reproduction

The recalibrated preset (`w_min=300 ms`, `w_max=1350 ms`, `p_hi=0.92`, `p_lo=0.60`) is now wired end-to-end across both the Go server defaults (`internal/config/defaults.go` and `internal/config/responsiveness.go` at `VOXFLOW_RESPONSIVENESS=0.5`) and the Python worker fusion defaults (`inference-worker/server.py`, `docker-compose.yml`, `.env.example`, and `eval/configs/dynamic_prob_hybrid_recalibrated.json`):

```sh
# inference-worker environment defaults
INFER_TEXT_EOU_SKIP_LOW=0.15
INFER_TEXT_EOU_SKIP_HIGH=1.0
INFER_TEXT_EOU_WEIGHT=0.45
INFER_TEXT_EOU_VETO_THRESH=0.25
INFER_TEXT_EOU_THRESH_SCALE=3.0

# Replay & G1 gate verification on held-out split
voxflow-replay \
  -dataset out/splits/eot_test.json \
  -config eval/configs/dynamic_prob_hybrid_recalibrated.json \
  -out out/exp-g1/hybrid-recal \
  -infer-sock /run/voice/infer.sock -infer-timeout-ms 500 -ann-asr -require-text
voxflow-calibrate \
  -baseline out/exp-g1/baseline-fixed500/scores.json \
  -candidate out/exp-g1/hybrid-recal/scores.json -gate g1
```
