# voxflow

<p align="center">
  <strong>English</strong> | <a href="./README.zh-CN.md">简体中文</a>
</p>

Full-duplex voice orchestration kernel and evaluation harness in Go + Python,
built for low-latency VAD, acoustic/semantic turn detection (EOU), full-duplex
barge-in arbitration, and reproducible virtual-clock calibration against locked
baselines.

> **Non-Commercial & Local Personal Learning Notice**: This repository is **strictly for local personal learning and research** — **no commercial use and no public release/redistribution of model weights or distilled derivatives**. Third-party model weights remain subject to their respective upstream licenses: in particular, `livekit/turn-detector` is governed by the LiveKit Model License (which restricts standalone use outside LiveKit Agents and prohibits using its outputs to develop non-LiveKit models, with no personal/research exception). Any local experimentation with it is strictly private and never published; for any external/redistributable setup, disable it via `TEXT_EOU_MODEL_DIR=off` (audio-only mode).

## Status

| Phase | Scope | State |
| :-- | :-- | :-- |
| **0** | Foundations, virtual-clock replay harness, synthetic pause baseline & Tier-A smoke | **completed** |
| **0+** | Live conversation path: WebSocket + browser client (FIR anti-aliasing resampler, AudioWorklet player) + Deepgram / OpenAI-compatible (provider thinking dialect + 400 backoff) / Cartesia + dynamic lexical endpointing + structured `log/slog` telemetry + layered config | **completed** (verified end-to-end) |
| **1** | Pause handling vertical slice: in-process Silero VAD v5 (CGO + ONNX Runtime bounded session pool), Python `inference-worker` with Smart Turn v3.2 int8 ONNX over UDS, `dynamic_prob` endpointing (`W(p)`, `w_max_digit_ms`, pluggable `TurnClassifier`), `eval/calibrate`, full EN+ZH `livekit/eot-bench-data` G1 calibration | **completed (G1 PASS: PIR -67.9%, Gap P50 -64.0 ms)** |
| **2** | Full-duplex barge-in arbitration (two-stage `duck`/`resume`/`flush`, `EchoGate`, escape hooks, `/v1/classify_backchannel`), spoken-progress context truncation, Pion WebRTC (Opus 20 ms + RTCP/NACK interceptors + transient disconnect grace + browser AEC3), duplex replay & G2 calibration ([Design](./docs/phase2-barge-in-design.md)) | **completed (G2 PASS: Recall 100%, FBR 0.0%, Stop P50 136 ms / P95 200 ms)** |
| **3** | Low-latency P0: side-effect-free speculative LLM prefetch (`EnablePrefetch` / `PPrefetch`, auto-disabled when tools are configured), pre-cached PCM filler clips (`FillerManager` / `FillerDelayMs`), Cartesia `max_buffer_delay_ms` tuning, and ZH/EN code-switching duplex barge-in (`g2_codeswitch_test.go`) | **P0 completed (G2-CS PASS); see [Architecture Roadmap](./docs/phase3-roadmap.md)** |
| **4** | Multilingual text EOU fusion (`text_prob`, LiveKit Turn Detector `v0.4.1-intl` + Smart Turn confidence/language-aware dynamic fusion), language-agnostic online adaptation (`SessionAdapter`), P1 interruptible tool calling with synchronous side-effect rollback auditing, multi-process `inference-worker` (`INFER_WORKERS`) + authenticated Prometheus `/metrics`, 8 kHz G.711 resampling & Twilio Media Streams adapter | **completed** |
| **5** | Universal zero-hardcoding multilingual engine: removed all hardcoded ZH/EN lexicons in Go & Python, language-agnostic acoustic+structural & pluggable ONNX multilingual backchannel classifier (`BACKCHANNEL_MODEL_DIR`), SNR-adaptive `EchoGate`, continuous `VOXFLOW_RESPONSIVENESS` `[0.0, 1.0]` control, universal Unicode script detection & chunking, punctuation-insensitive speculative prefetch, Cartesia word-level timestamp truncation (`add_timestamps`), `VOXFLOW_FILLER_DIR` live wiring, and zero-Base64 binary UDS inference framing (`/v1/predict_turn_bin`) | **completed** |
| **6** | **Route A: Inference Efficiency & Compact Dual-Head Multilingual Semantic Model** — Slice 6.1 delivers `HybridEOUPredictor` acoustic confidence short-circuit gating (`INFER_TEXT_EOU_SKIP_LOW/HIGH` + trailing-digit safeguard) and `ONNXBackchannelClassifier` gray-zone pre-filtering; Slices 6.2–6.4 replace the 378 MB `Qwen2.5-0.5B` and standalone Backchannel ONNX with a single `< 100 MB` INT8 dual-head encoder (`mmBERT-small` / `mDeBERTa-v3-xs`; [Plan](./docs/phase6-compact-eou-backchannel-plan.md)) | **Slice 6.1 completed; Slices 6.2–6.4 planned** |

## Overall Architecture

<p align="center">
  <img alt="voxflow Overall Architecture" src="./docs/assets/architecture-light.svg#gh-light-mode-only" width="100%">
  <img alt="voxflow Overall Architecture" src="./docs/assets/architecture-dark.svg#gh-dark-mode-only" width="100%">
</p>

**How the full-duplex loop works at a glance:**

- **Listen & Detect Turn End (`01 → 02 → 03`)**: Incoming audio passes through echo gating and in-process Silero VAD into streaming ASR; the core arbiter queries the Python inference worker over zero-Base64 binary UDS, fusing acoustic prosody and semantic completeness to avoid premature interruptions on slow speakers or dictated numbers.
- **Interrupt Without False Triggers (`03 ↔ 05 → 01`)**: Sustained speech during AI playout immediately ducks output volume (`duck`); backchannels or noise resume cleanly (`resume`), while real interruptions flush playback (`flush`), cancel upstream generation, and truncate conversation history by word-level spoken progress.
- **Smooth Out Upstream Jitter (`03 → 04 → 01`)**: Side-effect-free speculative LLM prefetch, `0 ms` pre-cached PCM fillers, and a hashed-wheel audio pacer decouple perceived responsiveness from upstream ASR / LLM / TTS latency spikes.

### Core Mechanisms

- **End-of-Utterance (EOU) & Anti-Interruption**: Runs acoustic prosody (`Smart Turn v3.2`) first with **low-confidence short-circuit gating & threshold recalibration** (skipping 0.5B Text EOU when `audio_prob <= 0.15` and skipping unfinalized partials by default via `INFER_TEXT_EOU_ON_PARTIAL=0`, while keeping `INFER_TEXT_EOU_SKIP_HIGH=1.0` so semantic veto remains active at high `audio_prob`), invoking `LiveKit Turn Detector v0.4.1-intl` (`INFER_TEXT_EOU_THRESH_SCALE=3.0`, `w_text=0.45`) before ASR-confidence and language-support fusion maps `eou_prob` linearly into `[w_min, w_max]` (`dynamic_prob`). A `450 ms` audio-text sync barrier caches `audio_prob` for finalized-ASR re-scoring, while universal trailing-digit extension (`w_max_digit_ms`) and per-call `SessionAdapter` online adaptation prevent cutting off slow speakers or dictated numbers.
- **Two-Stage Full-Duplex Barge-in & Backchannel Filtering**: During `Speaking`, continuous echo-clean VAD (`OnsetGateMs`) enters `InterruptPending` and immediately ducks client volume (`duck`) without killing `genCtx`. Stage 2 arbitrates in parallel via optional `EscapeMatcher` / `INFER_ESCAPE_PHRASES`, `ClassifyBackchannel` (`<= 80 ms` UDS budget, zero-hardcoding acoustic/structural or pluggable ONNX with gray-zone pre-filtering), and sustained speech (`DLongMs`): backchannels/noise recover cleanly (`resume`), while real interruptions atomically cancel LLM/tools/TTS, flush client playback (`10 ms` fade-out), promote overlap ASR to the next turn, and truncate `s.hist` via `PlayoutAck` + Cartesia word timestamps.
- **VAD & SNR-Adaptive `EchoGate`**: Runs in-process Silero VAD v5 through a bounded CGO ONNX session pool (`32 ms` frames, zero-CGO energy fallback). `EchoGate` continuously tracks noise floor, speech peak, and outbound reference energy from `Pacer` to suppress speaker bleed while preserving double-talk sensitivity across headsets, speakerphones, and 8 kHz telephony.
- **Third-Party Latency & Outage Mitigation**: Decouples user experience from upstream ASR/LLM/TTS jitter using end-to-end streaming (LLM SSE deltas chunked at first clause directly into Streaming TTS), side-effect-free speculative LLM prefetch (`eou_prob >= 0.60`), `0 ms` pre-cached PCM fillers for tail spikes or tool execution, Cartesia `max_buffer_delay_ms` tuning, WebSocket connection pooling (`internal/ws/pool.go`) + call-start provider warm-up, an idle-parked hashed-wheel `Pacer` with bounded catch-up, `asrRing` async ASR reconnect, and unified circuit-breaker failover across ASR, LLM, and TTS.

## Technology & Model Selection

| Layer | Selected Implementation | Alternatives Considered | Rationale & Extensibility |
| :-- | :-- | :-- | :-- |
| **VAD** | **Silero VAD v5** in-process via Go CGO + official `libonnxruntime` with a **bounded ORT session pool** (`-tags silero_onnx`, `internal/vad/silero_onnx.go`) | Pure-Go energy VAD (kept as fallback); RPC VAD in Python worker | Sub-millisecond per-32 ms frame without UDS hop overhead or global mutex contention across concurrent calls; zero-CGO Alpine build still works when `VOXFLOW_ENABLE_SILERO_ONNX=0`. |
| **Acoustic EOU (Turn Detection)** | **Smart Turn v3.2 CPU int8 ONNX** (`8.3 MB`, Whisper Tiny encoder, pure-NumPy `80x800` Slaney log-Mel in `inference-worker/server.py`) over **HTTP/1.1 keep-alive zero-Base64 binary UDS** (`/v1/predict_turn_bin`) with per-session ORT locks & immutable `PredictResult` | PyTorch/Transformers runtime; language-agnostic heuristic fallback | Zero `torch`/`transformers` dependency; CPU latency **P50=57 ms / P95=79 ms / P99=107 ms**; supports 23 languages natively. |
| **Endpoint Policy** | **`dynamic_prob`** (`internal/arbiter`) mapping `eou_prob` linearly across `[p_lo, p_hi]` into `[w_min, w_max]` + universal Unicode digit-sequence detection (`w_max_digit_ms`) + optional caller-supplied `TurnClassifier` seam | Fixed silence (`fixed-500ms`); caller-configured `dynamic_lexical` | Zero hardcoded language word lists; separates model scoring from deterministic sample-clock state machine with automatic degradation fallback. |
| **Text / Semantic EOU (`text_prob`)** | **LiveKit Turn Detector (`v0.4.1-intl`)** INT8 ONNX (`378 MB`, Qwen2.5-0.5B, 14 languages, pure `onnxruntime` + `tokenizers`) with **recalibrated gating & fusion** (`skip_low=0.15`, `skip_high=1.0`, `w_text=0.45`, `thresh_scale=3.0`; set `0.0`/`1.0` for GPU parallel mode) + **ASR-confidence & language-support dynamic fusion** | Lightweight English-only `v1.2.2-en`; acoustic-only mode (`TEXT_EOU_MODEL_DIR=off`); **Phase 6 Route A compact dual-head encoder** (`< 100 MB`) | Skips 0.5B inference on clear mid-turn continuations (`audio_prob <= 0.15`) while preserving high-`audio_prob` semantic veto and recalibrated probabilities; Phase 6 converges into a single compact dual-head encoder ([Route A](./docs/phase6-compact-eou-backchannel-plan.md)). |
| **Backchannel / Barge-in** | **Two-stage `BargeArbiter`** (`SNR-adaptive EchoGate`, optional `EscapeMatcher` domain hook) + **pluggable `ONNXBackchannelClassifier`** (`BACKCHANNEL_MODEL_DIR`, with **gray-zone pre-filtering**) or zero-weight language-agnostic `UniversalBackchannelClassifier` | Raw VAD-only (`vad_only`) | Zero hardcoded language lexicons; clear interruptions/escape phrases bypass ONNX inference; consistent across EN, ZH, JA, KO, DE, FR, ES, AR, HI, and code-switching. |
| **Media Transport & Browser Client** | **Pion WebRTC** (Opus 20 ms, default RTCP/NACK interceptors, serialized ICE restart, 12 s transient disconnect grace window, browser AEC3) + WebSocket fallback; modular ES client (`web/{app,waveform,transport,arch-graph,inspector,i18n}.js`) with EN/ZH-CN i18n, live architecture graph & interactive trace inspector | WebSocket-only PCM | Eliminates TCP head-of-line blocking, preserves Chrome AEC3, recovers smoothly from brief mobile/Wi-Fi drops. |
| **Per-Session Adaptation** | **`SessionAdapter`** (`internal/arbiter/adaptive.go`): proportionally adapts `WMaxMs`, `DLongMs`, and `BCThreshold` from pure behavioral/pause statistics (`pauseEMA`, `LateContinuation`, repeated `d_long`, `BargeResume`) | Static `.env` thresholds | Completely language-agnostic; zero extra compute overhead; adapts per speaker and resets cleanly on hangup. |
| **Evaluation Suites** | **`livekit/eot-bench-data`** (full EN + ZH: 2,088 turns, 2,516 pause spans for G1) + deterministic virtual-clock duplex suites (**G2**, **G2-CS**, **G2-ML**, **G3**) | Synthetic tone pause set (`cmd/synthpause`, kept for plumbing regression) | Reproducible virtual-clock calibration with manifest hashing and zero-flakiness CI regression gates. |
| **ASR / LLM / TTS** | Gladia / Deepgram `nova-3` / OpenAI-compatible streaming LLM (with interruptible tool calling) / Cartesia `sonic-3.6` (word-level timestamps) & Deepgram `aura`/`flux` streaming TTS (WS pooled) | Any provider behind `internal/provider` interfaces | Streaming-first adapters with declarative per-language lowest-cost model routing (`internal/provider/capabilities.go`), unified ASR/LLM/TTS circuit-breaker failover, call-start warm-up, dialect-aware LLM thinking control, and chunked ASR reconnect replay. |

## Phase 1 Calibration Results (G1 Gate)

Evaluated on the **stratified 70% held-out test split** of **`livekit/eot-bench-data`** (`1,462` files = `1,221` EN + `241` ZH, `1,810` pause spans, virtual clock, `-ann-asr -require-text`, `quality=ok`; all fusion/threshold tuning performed strictly on the separate 30% `eot_dev.json` split).
G1 Gate requirement: relative PIR reduction **`>= 50.0%`** vs. locked `fixed-500ms` baseline, and median Response Gap delta **`<= +100.0 ms`**.

| Experiment Arm | Key Settings | Overall PIR (EN / ZH) | Rel. PIR Reduction | Gap P50 / P95 | G1 Verdict |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `fixed-500ms` (locked baseline) | `fixed_silence_ms=500` | `0.398` (`0.445` / `0.289`) | — | `425 / 521 ms` | Baseline |
| `audio-only` (`Smart Turn v3.2`) | `TEXT_EOU_MODEL_DIR=off`, `w_max=1500ms` | `0.122` (`0.109` / `0.152`) | `-69.5%` | `337 / 1609 ms` | **PASS** |
| `hybrid-default` (Audio + Text) | `skip=0.15/0.92, w_text=0.65, scale=1.0` | `0.138` (`0.120` / `0.180`) | `-65.5%` | `329 / 1449 ms` | **PASS** |
| **`hybrid-recalibrated`** | **`skip=0.15/1.0, w_text=0.45, scale=3.0, w_max=1350ms`** | **`0.117` (`0.107` / `0.141`)** | **`-70.6%`** | **`389 / 1481 ms`** | **PASS** |

- **Why recalibration matters**: `turn-detector-v0.4.1-intl`'s `languages.json` thresholds (`zh=0.0066`, `en=0.011`) are recall-oriented binary cutoffs rather than probability midpoints. Scaling them via `INFER_TEXT_EOU_THRESH_SCALE=3.0`, setting `INFER_TEXT_EOU_SKIP_HIGH=1.0`, `INFER_TEXT_EOU_WEIGHT=0.45`, and `w_max=1350ms` eliminates mid-turn false boosts and simultaneously beats Audio-Only on Overall PIR, EN PIR, ZH PIR (`-7.3%`), and Response Gap P95 (`-128 ms` overall, `-154 ms` ZH).

- Smart Turn v3.2 CPU inference latency across 4,977 live replay predictions: **P50 = 57 ms**, **P95 = 79 ms**, **P99 = 107 ms**, degradation rate **0.24%** (12 / 4,989).
- Calibration presets in `eval/configs/`:
  - `eval/configs/dynamic_prob_conservative.json` (`p_hi=0.92, p_lo=0.60, w_min=300ms`) — lowest premature interruption rate (G1 PASS).
  - `eval/configs/dynamic_prob_balanced.json` (`p_hi=0.92, p_lo=0.60, w_min=200ms`) — lower response latency (~246–270 ms P50) while still clearing G1.

## Phase 2 Calibration Results (G2 Gate)

Evaluated on the deterministic EN+ZH virtual-clock duplex suite (`eval/calibrate/g2_test.go`, covering escape hooks, substantive corrections, bilingual backchannels, and non-speech noise), with CLI parity via `voxflow-replay -barge-strategy` and `voxflow-calibrate -gate g2`.
G2 Gate requirement: `Interruption Recall >= 90%`, `FBR <= 10%` (`>= 60%` relative reduction vs `vad_only`), `Time-to-Stop P50 <= 200 ms / P95 <= 300 ms`, `False-Interrupt Resume Rate >= 85%`.

| Experiment Arm | Interruption Recall | False Barge-in (FBR) | Relative FBR Reduction | Time-to-Stop P50 / P95 | False-Interrupt Resume | G2 Verdict |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| `vad_only` (baseline) | `100.0%` | `100.0%` | — | `72.0 / 72.0 ms` | — | Baseline |
| **`two_stage` (Two-Stage + Backchannel)** | **`100.0%`** | **`0.0%`** | **`-100.0%`** | **`136.0 / 200.0 ms`** | **`100.0%`** | **PASS** |

## Quick Start

### Local Go checks & synthetic baseline

```sh
make            # gofmt check, vet, race tests
make bench-allocs
make baseline   # synthetic pause set + fixed-500 ms baseline
make smoke      # Tier-A smoke: N sessions, mock providers, real clock
make web-test   # node --test for browser PCM/resampling/buffering logic
```

Requires Go 1.24+ (core media/orchestration kernel uses stdlib only; `github.com/pion/webrtc/v4` is used for the optional WebRTC transport).

### Docker Stack (Silero VAD v5 + Smart Turn v3.2 + LiveKit Turn Detector)

```sh
# 1. Fetch all ONNX models into ./models/ (16-thread parallel range download, retries, auto-skip existing)
./scripts/fetch_models.sh
# Optional flags: --silero-only | --smart-turn-only | --text-eou-intl | --text-eou-en | --no-text-eou | --force

# 2. Configure credentials and strategies in .env
cp .env.example .env

# 3. Build and start both inference-worker and voxflow-server (ONNX + Silero runtimes enabled by default)
./scripts/voxflow.sh rebuild
# Optional flags for lightweight / zero-CGO builds without local model runtimes: --no-onnx | --no-silero | --no-models
# Open 127.0.0.1:8080 in your browser and press "Start call"
```

### Reproducing Phase 1 G1 Calibration

```sh
# Fetch full EN+ZH livekit/eot-bench-data (2,088 items -> eval/datasets/eot-bench/)
python3 scripts/fetch_eot_bench.py --mode api --langs en zh

# Run calibrated dynamic_prob replay and compare against locked fixed-500ms baseline
docker compose run --rm -v "$(pwd)/eval:/app/eval:ro" --entrypoint /bin/sh voxflow-server -c \
  "voxflow-replay -dataset /app/eval/datasets/eot-bench/manifest.json \
     -config /app/eval/configs/dynamic_prob_conservative.json \
     -out /app/out/eot-full-silero-conservative \
     -vad-strategy silero -silero-model /models/silero_vad.onnx \
     -infer-sock /run/voice/infer.sock -ann-asr && \
   voxflow-calibrate -baseline /app/out/eot-full-fixed500/scores.json \
     -candidate /app/out/eot-full-silero-conservative/scores.json"
```

## Configuration

Configuration follows Go 12-Factor layering (highest precedence wins):

1. Compiled-in defaults (`internal/config.Default()`)
2. Optional JSON config file via `-config path/to/config.json` or `VOXFLOW_CONFIG` (`DisallowUnknownFields`; see `config.example.json`)
3. Environment variables (API keys and `VOXFLOW_TOKEN` are **env-only** and never serialized to JSON or plaintext logs; see `.env.example`)
4. Startup fail-fast validation (`Config.Validate()`)

Key environment overrides:

- **Continuous Responsiveness**: `VOXFLOW_RESPONSIVENESS` (`0.0` = most patient to `1.0` = snappiest, default `0.5`) — smoothly interpolates endpointing and barge-in baselines in one continuous knob; `SessionAdapter` and SNR-adaptive `EchoGate` further adapt online per call.
- **Providers (registry-driven & circuit-breaker failover)**: `VOXFLOW_ASR_PROVIDER` (`auto` | `gladia` | `deepgram`), `GLADIA_API_KEY`, `DEEPGRAM_API_KEY`, `VOXFLOW_LANGUAGE` (`multi` or any BCP-47 tag), `OPENAI_API_KEY`, `OPENAI_MODEL`, `OPENAI_BASE_URL`, `OPENAI_PROVIDER`, `OPENAI_ENABLE_THINKING`, `VOXFLOW_TTS_PROVIDER` (`auto` | `cartesia` | `deepgram`), `CARTESIA_API_KEY`, `CARTESIA_VOICE_ID`, `CARTESIA_MAX_BUFFER_DELAY_MS`, `DEEPGRAM_TTS_API_KEY`, `DEEPGRAM_TTS_MODEL`, `DEEPGRAM_TTS_VOICE`. Optional automatic failover overrides (`none` disables auto-detection): `VOXFLOW_ASR_FALLBACK_{PROVIDER,API_KEY,MODEL,URL}`, `VOXFLOW_LLM_FALLBACK_{PROVIDER,API_KEY,MODEL,BASE_URL}`, `VOXFLOW_TTS_FALLBACK_{PROVIDER,API_KEY,MODEL,VOICE_ID,URL}`
- **Auto-detected VAD / Endpointing / Barge-in**: VAD (`silero` when model + runtime are present, else `energy`), endpointing (`dynamic_prob` when an inference worker socket is reachable, else `dynamic_lexical`), and barge-in (`two_stage`) are chosen automatically with no strategy env enums. Optional overrides: `VOXFLOW_ENABLE_SILERO_ONNX` (`0` | `1`), `VOXFLOW_SILERO_MODEL_PATH`, `VOXFLOW_VAD_MIN_SILENCE_MS`, `VOXFLOW_ENABLE_PREFETCH` (`0` | `1`), `VOXFLOW_P_PREFETCH` (`0.60` default), `VOXFLOW_FILLER_DIR`, `VOXFLOW_FILLER_DELAY_MS` (`0` disabled), `VOXFLOW_WEBRTC_PORT`, `VOXFLOW_WEBRTC_NAT_1TO1_IP`, `VOXFLOW_WEBRTC_TURN_SHARED_SECRET`, `VOXFLOW_WEBRTC_TURN_TTL_SEC`, `VOXFLOW_WEBRTC_DISCONNECT_GRACE_MS` (`12000` default), `VOXFLOW_WEBRTC_CONNECT_TIMEOUT_MS` (`15000` default)
- **Inference Worker**: `VOXFLOW_INSTALL_ONNX` (`0` | `1`), `INFER_BACKEND` (`auto` | `smart_turn_onnx` | `heuristic`), `INFER_WORKERS` (`1` default; set `>1` for multi-process UDS worker pooling), `INFER_SOCKET_MODE` (`0660` default UDS permissions), `SMART_TURN_MODEL_PATH`, `TEXT_EOU_MODEL_DIR` (set `off` for audio-only mode), `INFER_TEXT_EOU_ON_PARTIAL` (`0` default; skips Text EOU on unfinalized partials), recalibrated Hybrid EOU defaults `INFER_TEXT_EOU_SKIP_LOW` (`0.15`), `INFER_TEXT_EOU_SKIP_HIGH` (`1.0`), `INFER_TEXT_EOU_WEIGHT` (`0.45`), `INFER_TEXT_EOU_VETO_THRESH` (`0.25`), `INFER_TEXT_EOU_THRESH_SCALE` (`3.0`), `BACKCHANNEL_MODEL_DIR` (optional multilingual ONNX backchannel classifier), `INFER_ESCAPE_PHRASES` (optional comma-separated domain escape phrases), `VOXFLOW_INFER_SOCKET`
- **Server, Drain & Security**: `TZ`, `VOXFLOW_ADDR`, `VOXFLOW_PORT`, `VOXFLOW_MAX_CALLS`, `VOXFLOW_MAX_CALL_MINUTES`, `VOXFLOW_PRESTOP_DELAY_MS` (`5000` default), `VOXFLOW_SHUTDOWN_TIMEOUT_MS` (`30000` default), `VOXFLOW_DRAIN_TIMEOUT_MS` (`0` = align with `MaxCallMinutes`), `VOXFLOW_TOKEN` (enforced via `Authorization: Bearer <token>` or `?token=` across `/ws`, `/rtc/*`, and `/metrics`), `VOXFLOW_LOG_LEVEL`, `VOXFLOW_LOG_FORMAT`

### Observability (`log/slog` & Prometheus `/metrics`)

Server logs use Go's standard `log/slog` with pre-bound `call_id` / `turn` / `gen`
attributes, static `snake_case` event names, and strongly typed `slog.Attr`
(enforced via `.golangci.yml`). Key events per call:

- `voxflow_listening`, `infer_timeout_calibrated`, `call_started`, `client_meta`, `language_switched`, `auto_hangup`, `call_ended`
- `turn_evaluated` (`eou_prob`, `audio_prob`, `text_prob`, `infer_ms`, `audio_infer_ms`, `text_infer_ms`, `queue_ms`, `user_text`, `model_version`), `adaptive_tuned`, `inference_degraded` (WARN)
- `turn_discarded` (WARN on empty transcript), `turn_committed`, `generation_cancelled` (WARN)
- `llm_timing`, `tts_request_sent`, `tts_first_audio`, `turn_summary`

## Documentation & Layout

- **Phase 2**: [Full-Duplex Barge-in & Arbitration Design](./docs/phase2-barge-in-design.md) ([简体中文](./docs/phase2-barge-in-design.zh-CN.md))
- **Phase 3**: [Architecture Roadmap (P0 / P1 / P2)](./docs/phase3-roadmap.md) ([简体中文](./docs/phase3-roadmap.zh-CN.md))
- **Phase 4**: [Hybrid Audio+Text EOU Calibration & Pareto Tuning Report](./docs/phase4-eou-hybrid-calibration.md) ([简体中文](./docs/phase4-eou-hybrid-calibration.zh-CN.md))
- **Phase 6**: [Compact Dual-Head Multilingual Semantic Model Plan (Route A)](./docs/phase6-compact-eou-backchannel-plan.md) ([简体中文](./docs/phase6-compact-eou-backchannel-plan.zh-CN.md))

```text
docs/                                               bilingual design & roadmap docs (EN + zh-CN)
cmd/{server,replay,calibrate,synthpause,llmprobe}   live server, offline runners & calibrator
config.example.json                                 layered JSON configuration template
.env.example                                        Docker Compose environment template
docker-compose.yml / Dockerfile                     two-container stack (Go server + Python worker)
inference-worker/                                   Python HTTP/1.1 UDS worker (multi-process + ONNX + tests)
scripts/                                            voxflow.sh, fetch_models.sh, fetch_eot_bench.py
web/                                                embedded modular ES browser client (app/waveform/transport/arch-graph/inspector/i18n/worklets)
internal/                                           clock audio vad state arbiter session pacer lang
                                                    provider telemetry telephony experiment replay
                                                    config live rtc ws chunker inference
eval/{schema,dataset,datasets,configs,scorers,calibrate,synth}
bench/                                              Tier-A smoke
.golangci.yml                                       golangci-lint v2 (incl. sloglint) rules
```
