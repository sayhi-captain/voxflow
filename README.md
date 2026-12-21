# voxflow

<p align="center">
  <strong>English</strong> | <a href="./README.zh-CN.md">简体中文</a>
</p>

Full-duplex voice orchestration kernel and evaluation harness in Go + Python,
built for low-latency VAD, acoustic/semantic turn detection (EOU), full-duplex
barge-in arbitration, and reproducible virtual-clock calibration against locked
baselines.

## Status

| Phase | Scope | State |
| :-- | :-- | :-- |
| **0** | Foundations, virtual-clock replay harness, synthetic pause baseline & Tier-A smoke | **completed** |
| **0+** | Live conversation path: WebSocket + browser client (FIR anti-aliasing resampler, AudioWorklet player) + Deepgram / OpenAI-compatible (provider thinking dialect + 400 backoff) / Cartesia + dynamic lexical endpointing + structured `log/slog` telemetry + layered config | **completed** (verified end-to-end) |
| **1** | Pause handling vertical slice: in-process Silero VAD v5 (CGO + ONNX Runtime bounded session pool), Python `inference-worker` with Smart Turn v3.2 int8 ONNX over UDS, `dynamic_prob` endpointing (`W(p)`, `w_max_digit_ms`, pluggable `TurnClassifier`), `eval/calibrate`, full EN+ZH `livekit/eot-bench-data` G1 calibration | **completed (G1 PASS: PIR -67.9%, Gap P50 -64.0 ms)** |
| **2** | Full-duplex barge-in arbitration (two-stage `duck`/`resume`/`flush`, `EchoGate`, escape hooks, `/v1/classify_backchannel`), spoken-progress context truncation, Pion WebRTC (Opus 20 ms + RTCP/NACK interceptors + transient disconnect grace + browser AEC3), duplex replay & G2 calibration ([Design](./docs/barge-in-design.md)) | **completed (G2 PASS: Recall 100%, FBR 0.0%, Stop P50 136 ms / P95 200 ms)** |
| **3** | Low-latency P0: side-effect-free speculative LLM prefetch (`EnablePrefetch` / `PPrefetch`, auto-disabled when tools are configured), pre-cached PCM filler clips (`FillerManager` / `FillerDelayMs`), Cartesia `max_buffer_delay_ms` tuning, and ZH/EN code-switching duplex barge-in (`g2_codeswitch_test.go`) | **P0 completed (G2-CS PASS); roadmap in [`docs/roadmap.md`](./docs/roadmap.md)** |
| **4** | Multilingual text EOU fusion (`text_prob`, LiveKit Turn Detector `v0.4.1-intl` + Smart Turn confidence/language-aware dynamic fusion), language-agnostic online adaptation (`SessionAdapter`), P1 interruptible tool calling with synchronous side-effect rollback auditing, multi-process `inference-worker` (`INFER_WORKERS`) + authenticated Prometheus `/metrics`, 8 kHz G.711 resampling & Twilio Media Streams adapter | **completed** |
| **5** | Universal zero-hardcoding multilingual engine: removed all hardcoded ZH/EN lexicons in Go & Python, language-agnostic acoustic+structural & pluggable ONNX multilingual backchannel classifier (`BACKCHANNEL_MODEL_DIR`), SNR-adaptive `EchoGate`, continuous `VOXFLOW_RESPONSIVENESS` `[0.0, 1.0]` control, universal Unicode script detection & chunking, punctuation-insensitive speculative prefetch, Cartesia word-level timestamp truncation (`add_timestamps`), `VOXFLOW_FILLER_DIR` live wiring, and zero-Base64 binary UDS inference framing (`/v1/predict_turn_bin`) | **completed** |

## Overall Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/assets/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./docs/assets/architecture-light.svg">
    <img alt="voxflow Overall Architecture" src="./docs/assets/architecture-light.svg" width="100%">
  </picture>
</p>

**How the full-duplex loop works at a glance:**

- **Listen & Detect Turn End (`01 → 02 → 03`)**: Incoming audio passes through echo gating and in-process Silero VAD into streaming ASR; the core arbiter queries the Python inference worker over zero-Base64 binary UDS, fusing acoustic prosody and semantic completeness to avoid premature interruptions on slow speakers or dictated numbers.
- **Interrupt Without False Triggers (`03 ↔ 05 → 01`)**: Sustained speech during AI playout immediately ducks output volume (`duck`); backchannels or noise resume cleanly (`resume`), while real interruptions flush playback (`flush`), cancel upstream generation, and truncate conversation history by word-level spoken progress.
- **Smooth Out Upstream Jitter (`03 → 04 → 01`)**: Side-effect-free speculative LLM prefetch, `0 ms` pre-cached PCM fillers, and a hashed-wheel audio pacer decouple perceived responsiveness from upstream ASR / LLM / TTS latency spikes.

<details>
<summary>Expand detailed component &amp; signal-flow diagram (Developer View)</summary>

```mermaid
flowchart TB
    subgraph Client["Client & Telephony Ingress"]
        Mic["Mic Ingress: WebRTC Opus+AEC3 / WS 16kHz FIR / 8kHz G.711 Twilio"]
        Spk["Playout: WebRTC Remote Audio / AudioWorklet (Duck / Resume / Fade+Flush / PlayoutAck)"]
    end

    subgraph Frontend["Acoustic Frontend & Resilient ASR (Go)"]
        Reframe["32ms Re-framer + 16s PCM Ring"]
        EchoGate["SNR-Adaptive EchoGate (AEC Warmup + Ref/Mic Ratio)"]
        VAD["Silero VAD v5 (In-Process CGO ONNX Pool) / Energy VAD"]
        ASR["Streaming ASR (Gladia / Deepgram) + asrRing Async Reconnect & Fallback"]
    end

    subgraph Arb["Turn-Taking & Full-Duplex Arbitration (Go)"]
        EOU["EOU Arbiter: dynamic_prob W(p) + 450ms Audio-Text Sync Barrier + SessionAdapter"]
        Barge["Two-Stage BargeArbiter: OnsetGate -> duck -> Escape / BC / DLong -> resume | flush"]
        Session["Session State Machine + Word-Timestamp Context Truncator (slog + Prometheus)"]
    end

    subgraph Worker["inference-worker (Python Multi-Process HTTP/1.1 Binary UDS)"]
        ST["Smart Turn v3.2 int8 ONNX (audio_prob, 23 langs)"]
        TextEOU["LiveKit Turn Detector v0.4.1-intl INT8 ONNX (text_prob, 14 langs)"]
        BC["ClassifyBackchannel (Universal Acoustic/Structural or Multilingual ONNX)"]
    end

    subgraph Outbound["Low-Latency Generation & Playout Pipeline (Go)"]
        Prefetch["Speculative LLM Prefetch (eou_prob >= 0.60, Side-Effect-Free)"]
        LLM["Streaming LLM + Interruptible Tools (Sync Side-Effect Rollback Audit)"]
        Filler["0ms Pre-Cached PCM Fillers (FillerManager)"]
        Chunker["Unicode Streaming Chunker -> TTS (Cartesia Sonic-3 + Word Timestamps)"]
        Pacer["Idle-Parked Hashed-Wheel Pacer (Bounded Catch-up)"]
    end

    Mic --> Reframe
    Reframe --> EchoGate --> VAD
    Reframe --> ASR
    VAD -->|"SpeechStart / SpeechEnd"| Session
    ASR -->|"Partial / Final + Confidence + Lang"| Session

    Session -->|"PredictTurnBin (Zero-Base64 UDS)"| ST
    ST <-->|"Parallel Confidence & Lang-Aware Fusion"| TextEOU
    ST -->|"eou_prob"| EOU
    EOU -->|"TurnCommitted / LateContinuation"| Session

    Session <-->|"VAD + Overlap ASR"| Barge
    Barge <-->|"ClassifyBackchannel (<=80ms)"| BC
    Barge -->|"duck / resume / flush"| Spk
    Spk -->|"PlayoutAck (played_samples)"| Session

    Session -.->|"EvaluatingEOU Speculation"| Prefetch
    Prefetch -.->|"Promote on Match / Cancel"| LLM
    Session --> LLM --> Chunker --> Pacer
    Session -.->|"Tail > FillerDelayMs"| Filler --> Pacer
    Pacer -->|"20ms Paced PCM"| Spk
    Pacer -.->|"Ref Energy"| EchoGate
```

</details>

### Core Mechanisms

- **End-of-Utterance (EOU) & Anti-Interruption**: Combines acoustic prosody (`Smart Turn v3.2`) and semantic completeness (`LiveKit Turn Detector v0.4.1-intl`) in parallel with ASR-confidence and language-support weighting, mapping `eou_prob` linearly into `[w_min, w_max]` (`dynamic_prob`). A `450 ms` audio-text sync barrier caches `audio_prob` and re-scores once ASR finalizes, while universal trailing-digit extension (`w_max_digit_ms`) and per-call `SessionAdapter` online adaptation prevent cutting off slow speakers or dictated numbers.
- **Two-Stage Full-Duplex Barge-in & Backchannel Filtering**: During `Speaking`, continuous echo-clean VAD (`OnsetGateMs`) enters `InterruptPending` and immediately ducks client volume (`duck`) without killing `genCtx`. Stage 2 arbitrates in parallel via optional `EscapeMatcher` / `INFER_ESCAPE_PHRASES`, `ClassifyBackchannel` (`<= 80 ms` UDS budget, zero-hardcoding acoustic/structural or pluggable ONNX), and sustained speech (`DLongMs`): backchannels/noise recover cleanly (`resume`), while real interruptions atomically cancel LLM/tools/TTS, flush client playback (`10 ms` fade-out), promote overlap ASR to the next turn, and truncate `s.hist` via `PlayoutAck` + Cartesia word timestamps.
- **VAD & SNR-Adaptive `EchoGate`**: Runs in-process Silero VAD v5 through a bounded CGO ONNX session pool (`32 ms` frames, zero-CGO energy fallback). `EchoGate` continuously tracks noise floor, speech peak, and outbound reference energy from `Pacer` to suppress speaker bleed while preserving double-talk sensitivity across headsets, speakerphones, and 8 kHz telephony.
- **Third-Party Latency & Outage Mitigation**: Decouples user experience from upstream ASR/LLM/TTS jitter using side-effect-free speculative LLM prefetch (`eou_prob >= 0.60`), `0 ms` pre-cached PCM fillers for tail spikes or tool execution, Unicode-aware first-clause streaming chunking, Cartesia `max_buffer_delay_ms` tuning, an idle-parked hashed-wheel `Pacer` with bounded catch-up, and `asrRing` async ASR reconnect + fallback provider failover.

## Technology & Model Selection

| Layer | Selected Implementation | Alternatives Considered | Rationale & Extensibility |
| :-- | :-- | :-- | :-- |
| **VAD** | **Silero VAD v5** in-process via Go CGO + official `libonnxruntime` with a **bounded ORT session pool** (`-tags silero_onnx`, `internal/vad/silero_onnx.go`) | Pure-Go energy VAD (kept as fallback); RPC VAD in Python worker | Sub-millisecond per-32 ms frame without UDS hop overhead or global mutex contention across concurrent calls; zero-CGO Alpine build still works when `VOXFLOW_ENABLE_SILERO_ONNX=0`. |
| **Acoustic EOU (Turn Detection)** | **Smart Turn v3.2 CPU int8 ONNX** (`8.3 MB`, Whisper Tiny encoder, pure-NumPy `80x800` Slaney log-Mel in `inference-worker/server.py`) over **HTTP/1.1 keep-alive zero-Base64 binary UDS** (`/v1/predict_turn_bin`) with per-session ORT locks & immutable `PredictResult` | PyTorch/Transformers runtime; language-agnostic heuristic fallback | Zero `torch`/`transformers` dependency; CPU latency **P50=57 ms / P95=79 ms / P99=107 ms**; supports 23 languages natively. |
| **Endpoint Policy** | **`dynamic_prob`** (`internal/arbiter`) mapping `eou_prob` linearly across `[p_lo, p_hi]` into `[w_min, w_max]` + universal Unicode digit-sequence detection (`w_max_digit_ms`) + optional caller-supplied `TurnClassifier` seam | Fixed silence (`fixed-500ms`); caller-configured `dynamic_lexical` | Zero hardcoded language word lists; separates model scoring from deterministic sample-clock state machine with automatic degradation fallback. |
| **Text / Semantic EOU (`text_prob`)** | **LiveKit Turn Detector (`v0.4.1-intl`)** INT8 ONNX (`378 MB`, Qwen2.5-0.5B, 14 languages, pure `onnxruntime` + `tokenizers`) running in parallel with Smart Turn + **ASR-confidence & language-support dynamic fusion** | Lightweight English-only `v1.2.2-en`; acoustic-only mode (leave `TEXT_EOU_MODEL_DIR` empty) | Evaluates `agent_text + user_text` completeness; automatically down-weights `text_prob` and trusts Smart Turn when ASR confidence is low or language is outside the 14-language table. |
| **Backchannel / Barge-in** | **Two-stage `BargeArbiter`** (`SNR-adaptive EchoGate`, optional `EscapeMatcher` domain hook) + **pluggable `ONNXBackchannelClassifier`** (`BACKCHANNEL_MODEL_DIR`) or zero-weight language-agnostic `UniversalBackchannelClassifier` | Raw VAD-only (`vad_only`) | Zero hardcoded language lexicons; works identically across EN, ZH, JA, KO, DE, FR, ES, AR, HI, and code-switching. |
| **Media Transport & Browser Client** | **Pion WebRTC** (Opus 20 ms, default RTCP/NACK interceptors, serialized ICE restart, 12 s transient disconnect grace window, browser AEC3) + WebSocket fallback; modular ES client (`web/{app,waveform,transport}.js`) | WebSocket-only PCM | Eliminates TCP head-of-line blocking, preserves Chrome AEC3, recovers smoothly from brief mobile/Wi-Fi drops. |
| **Per-Session Adaptation** | **`SessionAdapter`** (`internal/arbiter/adaptive.go`): proportionally adapts `WMaxMs`, `DLongMs`, and `BCThreshold` from pure behavioral/pause statistics (`pauseEMA`, `LateContinuation`, repeated `d_long`, `BargeResume`) | Static `.env` thresholds | Completely language-agnostic; zero extra compute overhead; adapts per speaker and resets cleanly on hangup. |
| **Evaluation Suites** | **`livekit/eot-bench-data`** (full EN + ZH: 2,088 turns, 2,516 pause spans for G1) + deterministic virtual-clock duplex suites (**G2**, **G2-CS**, **G2-ML**, **G3**) | Synthetic tone pause set (`cmd/synthpause`, kept for plumbing regression) | Reproducible virtual-clock calibration with manifest hashing and zero-flakiness CI regression gates. |
| **ASR / LLM / TTS** | Gladia / Deepgram `nova-3` / OpenAI-compatible streaming LLM (with interruptible tool calling) / Cartesia `sonic-3` (word-level timestamps) | Any provider behind `internal/provider` interfaces | Streaming-first adapters with dialect-aware LLM thinking control, HTTP 400 automatic backoff, and chunked ASR reconnect replay. |

## Phase 1 Calibration Results (G1 Gate)

Evaluated on full EN+ZH **`livekit/eot-bench-data`** (`2,088` files, `2,516` pause spans, virtual clock, `quality=ok`).
G1 Gate requirement: relative PIR reduction **`>= 50.0%`** vs. locked `fixed-500ms` baseline, and median Response Gap delta **`<= +100.0 ms`**.

| Experiment Arm | Config / Thresholds | PIR (audio) | Relative PIR Reduction | Response Gap P50 | Gap Delta | G1 Verdict |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| `fixed-500ms` (locked baseline) | `fixed_silence_ms=500` | `0.457` | — | `425.0 ms` | — | Baseline |
| `dynamic_lexical` | `750 / 1200 / 450 ms` | `0.449` | `-1.8%` | `425.0 ms` | `0.0 ms` | FAIL |
| `dynamic_prob` (default) | `p_hi=0.80, p_lo=0.30, w_min=200ms` | `0.236` | `-48.3%` | `233.0 ms` | `-192.0 ms` | FAIL |
| **`dynamic_prob_conservative`** | **`p_hi=0.92, p_lo=0.60, w_min=300ms`** | **`0.147`** | **`-67.9%`** | **`361.0 ms`** | **`-64.0 ms`** | **PASS** |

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
- **Providers (registry-driven)**: `VOXFLOW_ASR_PROVIDER` (`auto` | `gladia` | `deepgram`), `GLADIA_API_KEY`, `DEEPGRAM_API_KEY`, `VOXFLOW_LANGUAGE` (`multi` or any BCP-47 tag), `OPENAI_API_KEY`, `OPENAI_MODEL`, `OPENAI_BASE_URL`, `OPENAI_PROVIDER`, `OPENAI_ENABLE_THINKING`, `VOXFLOW_TTS_PROVIDER` (`auto` | `cartesia` | `openai`), `CARTESIA_API_KEY`, `CARTESIA_VOICE_ID`, `CARTESIA_MAX_BUFFER_DELAY_MS`
- **Auto-detected VAD / Endpointing / Barge-in**: VAD (`silero` when model + runtime are present, else `energy`), endpointing (`dynamic_prob` when an inference worker socket is reachable, else `dynamic_lexical`), and barge-in (`two_stage`) are chosen automatically with no strategy env enums. Optional overrides: `VOXFLOW_ENABLE_SILERO_ONNX` (`0` | `1`), `VOXFLOW_SILERO_MODEL_PATH`, `VOXFLOW_VAD_MIN_SILENCE_MS`, `VOXFLOW_ENABLE_PREFETCH` (`0` | `1`), `VOXFLOW_P_PREFETCH` (`0.60` default), `VOXFLOW_FILLER_DIR`, `VOXFLOW_FILLER_DELAY_MS` (`0` disabled), `VOXFLOW_WEBRTC_PORT`, `VOXFLOW_WEBRTC_NAT_1TO1_IP`, `VOXFLOW_WEBRTC_DISCONNECT_GRACE_MS` (`12000` default), `VOXFLOW_WEBRTC_CONNECT_TIMEOUT_MS` (`15000` default)
- **Inference Worker**: `VOXFLOW_INSTALL_ONNX` (`0` | `1`), `INFER_BACKEND` (`auto` | `smart_turn_onnx` | `heuristic`), `INFER_WORKERS` (`1` default; set `>1` for multi-process UDS worker pooling), `INFER_SOCKET_MODE` (`0660` default UDS permissions), `SMART_TURN_MODEL_PATH`, `TEXT_EOU_MODEL_DIR`, `BACKCHANNEL_MODEL_DIR` (optional multilingual ONNX backchannel classifier), `INFER_ESCAPE_PHRASES` (optional comma-separated domain escape phrases), `VOXFLOW_INFER_SOCKET`
- **Server & Security**: `TZ`, `VOXFLOW_ADDR`, `VOXFLOW_PORT`, `VOXFLOW_MAX_CALLS`, `VOXFLOW_MAX_CALL_MINUTES`, `VOXFLOW_TOKEN` (enforced via `Authorization: Bearer <token>` or `?token=` across `/ws`, `/rtc/*`, and `/metrics`), `VOXFLOW_LOG_LEVEL`, `VOXFLOW_LOG_FORMAT`

### Observability (`log/slog` & Prometheus `/metrics`)

Server logs use Go's standard `log/slog` with pre-bound `call_id` / `turn` / `gen`
attributes, static `snake_case` event names, and strongly typed `slog.Attr`
(enforced via `.golangci.yml`). Key events per call:

- `voxflow_listening`, `infer_timeout_calibrated`, `call_started`, `client_meta`, `language_switched`, `auto_hangup`, `call_ended`
- `turn_evaluated` (`eou_prob`, `audio_prob`, `text_prob`, `infer_ms`, `audio_infer_ms`, `text_infer_ms`, `queue_ms`, `user_text`, `model_version`), `adaptive_tuned`, `inference_degraded` (WARN)
- `turn_discarded` (WARN on empty transcript), `turn_committed`, `generation_cancelled` (WARN)
- `llm_timing`, `tts_request_sent`, `tts_first_audio`, `turn_summary`

## Documentation & Layout

- [Full-Duplex Barge-in & Arbitration Design](./docs/barge-in-design.md) ([简体中文](./docs/barge-in-design.zh-CN.md))
- [Architecture Roadmap (P0 / P1 / P2)](./docs/roadmap.md) ([简体中文](./docs/roadmap.zh-CN.md))

```text
docs/                                               bilingual design & roadmap docs (EN + zh-CN)
cmd/{server,replay,calibrate,synthpause,llmprobe}   live server, offline runners & calibrator
config.example.json                                 layered JSON configuration template
.env.example                                        Docker Compose environment template
docker-compose.yml / Dockerfile                     two-container stack (Go server + Python worker)
inference-worker/                                   Python HTTP/1.1 UDS worker (multi-process + ONNX + tests)
scripts/                                            voxflow.sh, fetch_models.sh, fetch_eot_bench.py
web/                                                embedded modular ES browser client (app/waveform/transport/worklets)
internal/                                           clock audio vad state arbiter session pacer lang
                                                    provider telemetry telephony experiment replay
                                                    config live rtc ws chunker inference
eval/{schema,dataset,datasets,configs,scorers,calibrate,synth}
bench/                                              Tier-A smoke
proto/                                              inference.proto
.golangci.yml                                       golangci-lint v2 (incl. sloglint) rules
```
