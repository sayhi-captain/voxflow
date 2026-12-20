# voxflow

<p align="center">
  <strong>English</strong> | <a href="./README.zh-CN.md">简体中文</a>
</p>

In-call capability verification service: a Go full-duplex orchestration kernel
plus an evaluation harness for comparing VAD, turn-detection, and barge-in
policies against locked baselines. Implements *Architecture Design v2: In-Call
Capability Verification Service* (`in-call-verification-service-design-v2.md`).

## Status

| Phase | Scope | State |
| :-- | :-- | :-- |
| **0** | Foundations, virtual-clock replay harness, synthetic pause baseline & Tier-A smoke | **completed** |
| **0+** | Live conversation path: WebSocket + browser client (FIR anti-aliasing resampler, AudioWorklet player) + Deepgram / OpenAI-compatible (provider thinking dialect + 400 backoff) / Cartesia + dynamic lexical endpointing + structured `log/slog` telemetry + layered config | **completed** (verified end-to-end) |
| **1** | Pause handling vertical slice: in-process Silero VAD v5 (CGO + ONNX Runtime), Python `inference-worker` with Smart Turn v3.2 int8 ONNX over UDS, `dynamic_prob` endpointing (`W(p)`, `w_max_digit_ms`, pluggable `TurnClassifier` terminal fast path), `eval/calibrate`, full EN+ZH `livekit/eot-bench-data` G1 calibration | **completed (G1 PASS: PIR -67.9%, Gap P50 -64.0 ms)** |
| **2** | Full-duplex barge-in arbitration (two-stage `duck`/`resume`/`flush`, `EchoGate`, escape keywords, `/v1/classify_backchannel`), spoken-progress context truncation, Pion WebRTC (Opus 20 ms + browser AEC3 + smooth volume ramping), duplex replay & G2 calibration (`voxflow-replay -barge-strategy`, `voxflow-calibrate -gate g2`) | **completed (G2 PASS: Recall 100%, FBR 0.0%, Stop P50 136 ms / P95 200 ms)** |
| **3** | Low-latency P0: side-effect-free speculative LLM prefetch (`EnablePrefetch` / `PPrefetch`), pre-cached PCM filler clips (`FillerManager` / `FillerDelayMs`), Cartesia `max_buffer_delay_ms` tuning, and ZH/EN code-switching duplex barge-in (`g2_codeswitch_test.go`) | **P0 completed (G2-CS PASS); P2 roadmap in [`docs/roadmap-v3.md`](./docs/roadmap-v3.md)** |
| **Phase 4** | Multilingual text EOU fusion (`text_prob`, LiveKit Turn Detector `v0.4.1-intl` + Smart Turn confidence/language-aware dynamic fusion), language-agnostic online adaptation (`SessionAdapter`), P1 interruptible tool calling (function calling), multi-process `inference-worker` (`INFER_WORKERS`) + Prometheus `/metrics`, 8 kHz G.711 resampling & Twilio Media Streams adapter | **completed** |
| **Phase 5** | Universal zero-hardcoding multilingual engine: removed all hardcoded ZH/EN lexicons in Go & Python, language-agnostic acoustic+structural & pluggable ONNX multilingual backchannel classifier (`BACKCHANNEL_MODEL_DIR`), SNR-adaptive `EchoGate`, continuous `VOXFLOW_RESPONSIVENESS` `[0.0, 1.0]` control, universal Unicode script detection & chunking, punctuation-insensitive speculative prefetch, Cartesia word-level timestamp truncation (`add_timestamps`), `VOXFLOW_FILLER_DIR` live wiring, and zero-Base64 binary UDS inference framing (`/v1/predict_turn_bin`) | **completed** |

## Overall Architecture

```mermaid
flowchart LR
    subgraph Client["Client / Audio Ingress"]
        Mic["Browser Mic (48kHz -> 16kHz FIR) / WAV Replay"]
        Spk["AudioWorklet Player (16kHz PCM16)"]
    end

    subgraph Server["voxflow-server (Go Kernel)"]
        Reframe["Re-framer (32ms / 512 samples) + 16s Ring"]
        VAD["Silero VAD v5 (In-Process CGO ONNX) / Energy VAD"]
        ASR["Streaming ASR Adapter (Deepgram Nova-3)"]
        Clf["TurnClassifier (Lexical / Pluggable Model Seam)"]
        Arbiter["Arbiter: dynamic_prob W(p) State Machine"]
        Session["Session State Machine & Telemetry (slog)"]
        LLM["Streaming LLM (OpenAI-Compatible)"]
        Chunker["Streaming Sentence/Clause Chunker"]
        TTS["Streaming TTS Adapter (Cartesia Sonic-3)"]
    end

    subgraph Worker["inference-worker (Python Sidecar via Binary UDS)"]
        ST["Smart Turn v3.2 CPU int8 ONNX (audio_prob, 23 langs)"]
        TextEOU["LiveKit Turn Detector v0.4.1-intl INT8 ONNX (text_prob, 14 langs)"]
        BC["ClassifyBackchannel (Universal Acoustic/Structural or Multilingual ONNX)"]
    end

    Mic --> Reframe
    Reframe --> VAD
    Reframe --> ASR
    VAD -->|"VADSpeechStart / VADSpeechEnd"| Session
    ASR -->|"Partial / Final + Confidence + Lang"| Session
    Session -->|"PredictTurnBin (Binary UDS /run/voice/infer.sock, zero-Base64)"| ST
    ST -->|"eou_prob (confidence & lang-aware fusion)"| Arbiter
    TextEOU -->|"semantic veto / dynamic-weight fusion"| ST
    Session --> Clf
    Clf -->|"Universal Digit / Optional Domain Seam"| Arbiter
    Arbiter -->|"TurnCommitted"| Session
    Session --> LLM --> Chunker --> TTS --> Spk
```

## Technology & Model Selection

| Layer | Selected Implementation | Alternatives Considered | Rationale & Extensibility |
| :-- | :-- | :-- | :-- |
| **VAD** | **Silero VAD v5** in-process via Go CGO + official `libonnxruntime` (`-tags silero_onnx`, `internal/vad/silero_onnx.go`) | Pure-Go energy VAD (kept as fallback); RPC VAD in Python worker | Sub-millisecond per-32 ms frame without UDS hop overhead; zero-CGO Alpine build still works when `VOXFLOW_ENABLE_SILERO_ONNX=0`. |
| **Acoustic EOU (Turn Detection)** | **Smart Turn v3.2 CPU int8 ONNX** (`8.3 MB`, Whisper Tiny encoder, pure-NumPy `80x800` Slaney log-Mel in `inference-worker/server.py`) over **zero-Base64 binary UDS** (`/v1/predict_turn_bin`) | PyTorch/Transformers runtime; language-agnostic universal fallback | Zero `torch`/`transformers` dependency; CPU latency **P50=57 ms / P95=79 ms / P99=107 ms**; supports 23 languages natively. |
| **Endpoint Policy** | **`dynamic_prob`** (`internal/arbiter`) mapping `eou_prob` linearly across `[p_lo, p_hi]` into `[w_min, w_max]` + universal Unicode digit-sequence detection (`w_max_digit_ms`) + optional caller-supplied `TurnClassifier` seam | Fixed silence (`fixed-500ms`); caller-configured `dynamic_lexical` | Zero hardcoded language word lists; separates model scoring from deterministic sample-clock state machine with automatic degradation fallback. |
| **Text / Semantic EOU (`text_prob`)** | **LiveKit Turn Detector (`v0.4.1-intl`)** INT8 ONNX (`378 MB`, Qwen2.5-0.5B, 14 languages, pure `onnxruntime` + `tokenizers`) running in parallel with Smart Turn + **ASR-confidence & language-support dynamic fusion** | Lightweight English-only `v1.2.2-en`; acoustic-only mode (leave `TEXT_EOU_MODEL_DIR` empty) | Evaluates `agent_text + user_text` completeness; automatically down-weights `text_prob` and trusts Smart Turn when ASR confidence is low or language is outside the 14-language table. |
| **Backchannel / Barge-in** | **Two-stage `BargeArbiter`** (`SNR-adaptive EchoGate`, optional `EscapeMatcher` domain hook) + **pluggable `ONNXBackchannelClassifier`** (`BACKCHANNEL_MODEL_DIR`) or zero-weight language-agnostic `UniversalBackchannelClassifier` | Raw VAD-only (`vad_only`) | Zero hardcoded language lexicons; works identically across EN, ZH, JA, KO, DE, FR, ES, AR, HI, and code-switching. |
| **Per-Session Adaptation** | **`SessionAdapter`** (`internal/arbiter/adaptive.go`): proportionally adapts `WMaxMs`, `DLongMs`, and `BCThreshold` from pure behavioral/pause statistics (`pauseEMA`, `LateContinuation`, repeated `d_long`, `BargeResume`) | Static `.env` thresholds | Completely language-agnostic; zero extra compute overhead; adapts per speaker and resets cleanly on hangup. |
| **Pause Evaluation Dataset** | **`livekit/eot-bench-data`** (full EN + ZH: 2,088 turns, 2,516 pause spans via `scripts/fetch_eot_bench.py`) | Synthetic tone pause set (`cmd/synthpause`, kept for plumbing regression) | Real human conversational pauses + EOT annotations across English and Chinese; reproducible manifest hash (`972a2eaab454`). |
| **Barge-in Dataset (Phase 2)** | Planned: **`Soul-AILab/SoulX-Duplug-Eval`** | Custom recorded barge-in set | Full-duplex interruption & backchannel evaluation candidate for Phase 2. |
| **ASR / LLM / TTS** | Deepgram `nova-3` / OpenAI-compatible streaming LLM / Cartesia `sonic-3` | Any provider behind `internal/provider` interfaces | Streaming-first adapters with dialect-aware LLM thinking control and HTTP 400 automatic backoff. |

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
- Two ready-to-use calibration presets are checked in under `eval/configs/`:
  - `eval/configs/dynamic_prob_conservative.json` (`p_hi=0.92, p_lo=0.60, w_min=300ms`) — lowest premature interruption rate (G1 PASS).
  - `eval/configs/dynamic_prob_balanced.json` (`p_hi=0.92, p_lo=0.60, w_min=200ms`) — lower response latency (~246–270 ms P50) while still clearing G1.

## Phase 2 Calibration Results (G2 Gate)

Evaluated on the deterministic EN+ZH virtual-clock duplex suite (`eval/calibrate/g2_test.go`, covering escape keywords, substantive corrections, bilingual backchannels, and non-speech noise), with CLI parity via `voxflow-replay -barge-strategy` and `voxflow-calibrate -gate g2`.
G2 Gate requirement: `Interruption Recall >= 90%`, `FBR <= 10%` (`>= 60%` relative reduction vs `vad_only`), `Time-to-Stop P50 <= 200 ms / P95 <= 300 ms`, `False-Interrupt Resume Rate >= 85%`.

| Experiment Arm | Interruption Recall | False Barge-in (FBR) | Relative FBR Reduction | Time-to-Stop P50 / P95 | False-Interrupt Resume | G2 Verdict |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| `vad_only` (baseline) | `100.0%` | `100.0%` | — | `72.0 / 72.0 ms` | — | Baseline |
| **`two_stage` (Two-Stage + Backchannel)** | **`100.0%`** | **`0.0%`** | **`-100.0%`** | **`136.0 / 200.0 ms`** | **`100.0%`** | **PASS** |

## What is Implemented Today

- `internal/clock`: `Clock` with real and **virtual** implementations (deterministic deadline-ordered virtual timers).
- `internal/audio`: 512-sample/20 ms **re-framer**, 16 s **raw ring**, 8 kHz ↔ 16 kHz **G.711 μ-law/A-law & polyphase FIR resampler** (`internal/audio/resample.go`), pooled buffers, WAV IO. Zero-alloc guarded.
- `internal/vad`: tick-batched `Engine`, hysteresis tracker with **acoustic-truth** timestamps and onset tolerance, `energy` RMS+ZCR hiss filter, and in-process **Silero VAD v5** ONNX runner (`internal/vad/silero_onnx.go`, build tag `silero_onnx`).
- `internal/state`: full design 4.6 **transition table** and **`turn_id` / `gen_id`** ID spaces with ingress validators.
- `internal/arbiter`: `Endpoint` (`TextAware`, `ProbAware`, `AdaptiveEndpoint`), pluggable `TurnClassifier` strategy factories (`fixed`, `dynamic_lexical`, `dynamic_prob`), two-stage full-duplex `BargeArbiter` (`EchoGate`, escape keywords, `DVerify`/`DLong`, false-interrupt resume), and per-session online `SessionAdapter` (`internal/arbiter/adaptive.go`).
- `internal/inference` & `inference-worker/`: UDS/TCP client with startup warmup-calibrated deadline budget (auto-detected from `/healthz` `warmup_ms`, fallback `500 ms`, optional override via `VOXFLOW_INFER_TIMEOUT_MS`) and Python sidecar supporting **multi-process worker scaling (`INFER_WORKERS`)**, auto CPU thread allocation, `heuristic`, `smart_turn_onnx`, `HybridEOUPredictor` (`Smart Turn v3.2` + `LiveKit Turn Detector v0.4.1-intl` parallel fusion with cached-audio text-only re-evaluation), and `/v1/classify_backchannel`.
- `internal/chunker`: configurable streaming sentence/clause chunker for low-latency TTS first-chunk emission.
- `internal/config`: layered configuration (`Default()` -> optional JSON file -> env var overrides -> fail-fast `Validate()`), with `Secret` redaction via `slog.LogValuer`.
- `internal/session`: per-call orchestration producing the canonical 5-stage timeline (`s1_endpoint_ms`, `s3_route_ms`, `s4_llm_ttft_ms`, `s4_first_sentence_ms`, `s5_tts_ttfb_ms`, `llm_reasoning_ms`), async `PredictTurn` & `ClassifyBackchannel` dispatch, **side-effect-free speculative prefetch (`prefetch.go`)**, **pre-cached PCM filler clips (`filler.go`)**, **interruptible tool calling (`tools.go`)**, barge-in cancellation + `PlayoutAck` context truncation, `[[END_CALL]]` farewell hangup, and hallucinated `[interrupted]` marker stripping.
- `internal/telephony`: **Twilio Media Streams** WebSocket adapter (8 kHz μ-law codec, automatic 8 kHz ↔ 16 kHz resampling bridge, and barge-in `clear` directives).
- `internal/rtc`, `internal/live` & `web/`: **Pion WebRTC (Opus 20 ms + browser AEC3 + smooth volume ramping)** and WebSocket dual transport, plus embedded browser client (`web/mic-worklet.js`, `web/player-worklet.js`, live language switching, `client_meta`).
- `internal/pacer`: shared 5 ms **hashed timer-wheel** pacer with lateness accounting. Zero-alloc guarded.
- `internal/provider/{deepgram,openai,cartesia}`: real vendor adapters plus clock-driven mocks.
- `internal/telemetry`, `internal/experiment`: event schema (design 6.3), JSONL timelines, **run manifest**, zero-dependency **Prometheus `/metrics`** exposition (`internal/telemetry/prom.go`, wired on `cmd/server`), Appendix B defaults with config hash.
- `eval/`: annotation schema + guide, dataset manifests with content hash, scorers (PIR, Response Gap, excess wait, FBR, interruption recall), `eval/calibrate` G1 gate comparator & grid search, `eval/configs` presets, seeded synthetic pause set.
- `cmd/{server,replay,calibrate,synthpause,llmprobe}`, `bench/`, `scripts/`: live server, replay runner, G1 calibrator, synthetic generator, LLM latency probe, Tier-A smoke test, model & dataset fetch scripts, Docker lifecycle helper.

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

# 3. Build and start both inference-worker (--onnx) and voxflow-server (--silero)
./scripts/voxflow.sh rebuild --onnx --silero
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
- **Auto-detected VAD / Endpointing / Barge-in**: VAD (`silero` when model + runtime are present, else `energy`), endpointing (`dynamic_prob` when an inference worker socket is reachable, else `dynamic_lexical`), and barge-in (`two_stage`) are chosen automatically with no strategy env enums. Optional overrides: `VOXFLOW_ENABLE_SILERO_ONNX` (`0` | `1`), `VOXFLOW_SILERO_MODEL_PATH`, `VOXFLOW_VAD_MIN_SILENCE_MS`, `VOXFLOW_ENABLE_PREFETCH` (`0` | `1`), `VOXFLOW_P_PREFETCH` (`0.60` default), `VOXFLOW_FILLER_DIR`, `VOXFLOW_FILLER_DELAY_MS` (`0` disabled), `VOXFLOW_WEBRTC_PORT`, `VOXFLOW_WEBRTC_NAT_1TO1_IP`
- **Inference Worker**: `VOXFLOW_INSTALL_ONNX` (`0` | `1`), `INFER_BACKEND` (`auto` | `smart_turn_onnx` | `heuristic`), `INFER_WORKERS` (`1` default; set `>1` for multi-process UDS worker pooling), `SMART_TURN_MODEL_PATH`, `TEXT_EOU_MODEL_DIR`, `BACKCHANNEL_MODEL_DIR` (optional multilingual ONNX backchannel classifier), `INFER_ESCAPE_PHRASES` (optional comma-separated domain escape phrases), `VOXFLOW_INFER_SOCKET`
- **Server & Logging**: `TZ`, `VOXFLOW_ADDR`, `VOXFLOW_PORT`, `VOXFLOW_MAX_CALLS`, `VOXFLOW_MAX_CALL_MINUTES`, `VOXFLOW_TOKEN`, `VOXFLOW_LOG_LEVEL`, `VOXFLOW_LOG_FORMAT`

### Observability (`log/slog`)

Server logs use Go's standard `log/slog` with pre-bound `call_id` / `turn` / `gen`
attributes, static `snake_case` event names, and strongly typed `slog.Attr`
(enforced via `.golangci.yml`). Key events per call:

- `voxflow_listening`, `infer_timeout_calibrated`, `call_started`, `client_meta`, `language_switched`, `auto_hangup`, `call_ended`
- `turn_evaluated` (`eou_prob`, `audio_prob`, `text_prob`, `infer_ms`, `audio_infer_ms`, `text_infer_ms`, `queue_ms`, `user_text`, `model_version`), `adaptive_tuned`, `inference_degraded` (WARN)
- `turn_discarded` (WARN on empty transcript), `turn_committed`, `generation_cancelled` (WARN)
- `llm_timing`, `tts_request_sent`, `tts_first_audio`, `turn_summary`

## Deviations from the Design

1. **`TurnCommitted` event added** to the design 6.3 list; metric definitions in 7.3 (`commit_ts`) need it.
2. **State table**: `Listening + NoSpeechTimeout -> Thinking` added; `Thinking + LateContinuation -> Listening` chosen where the table says "EvaluatingEOU / Listening".
3. **Providers are callback-style** (`sink func(...)`) rather than channels, keeping virtual-clock runs single-threaded and deterministic.
4. **Config is JSON + env vars** (`internal/config`, `config.example.json`, `.env.example`, no YAML dependency).
5. **Server-side resampling**: offline WAV loading (`LoadWAV16k`) remains 16 kHz; 8 kHz telephony resampling (G.711 μ-law/A-law + polyphase FIR) is implemented in `internal/audio/resample.go` and `internal/telephony/twilio.go`, while browser capture continues to resample client-side via `web/mic-worklet.js`.

## Layout

```text
docs/roadmap-v3.md                                  P0/P1/P2 roadmap & future milestones
cmd/{server,replay,calibrate,synthpause,llmprobe}   live server, offline runners & calibrator
config.example.json                                 layered JSON configuration template
.env.example                                        Docker Compose environment template
docker-compose.yml / Dockerfile                     two-container stack (Go server + Python worker)
inference-worker/                                   Python UDS worker (multi-process + Smart Turn v3.2 + tests)
scripts/                                            voxflow.sh, fetch_models.sh, fetch_eot_bench.py
web/                                                embedded browser test client (AudioWorklet + FIR)
internal/                                           clock audio vad state arbiter session pacer
                                                    provider telemetry telephony experiment replay
                                                    config live rtc ws chunker inference
eval/{schema,dataset,datasets,configs,scorers,calibrate,synth}
bench/                                              Tier-A smoke
proto/                                              inference.proto
.golangci.yml                                       golangci-lint v2 (incl. sloglint) rules
```
