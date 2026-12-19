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
| **2** | Barge-in arbitration (`ClassifyBackchannel`), cancel/fade/flush, simulated user, Pion WebRTC | next |
| **3** | Intent fast path (`Embed`) and safe speculation | not started |
| **4** | Scale, multilingual text EOU fusion (`text_prob`), and inference tuning | not started |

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

    subgraph Worker["inference-worker (Python Sidecar via UDS)"]
        ST["Smart Turn v3.2 CPU int8 ONNX (audio_prob)"]
        TextEOU["Roadmap: Multilingual Text EOU (text_prob)"]
        BC["Roadmap Phase 2: Backchannel / Embed"]
    end

    Mic --> Reframe
    Reframe --> VAD
    Reframe --> ASR
    VAD -->|"VADSpeechStart / VADSpeechEnd"| Session
    ASR -->|"Partial / Final Transcript"| Session
    Session -->|"PredictTurn (UDS /run/voice/infer.sock, 150ms budget)"| ST
    ST -->|"eou_prob (audio_prob)"| Arbiter
    TextEOU -.->|"future text_prob fusion"| Arbiter
    Session --> Clf
    Clf -->|"TurnTerminal / Digit Dictation"| Arbiter
    Arbiter -->|"TurnCommitted"| Session
    Session --> LLM --> Chunker --> TTS --> Spk
```

## Technology & Model Selection

| Layer | Selected Implementation | Alternatives Considered | Rationale & Extensibility |
| :-- | :-- | :-- | :-- |
| **VAD** | **Silero VAD v5** in-process via Go CGO + official `libonnxruntime` (`-tags silero_onnx`, `internal/vad/silero_onnx.go`) | Pure-Go energy VAD (kept as default/fallback); RPC VAD in Python worker | Sub-millisecond per-32 ms frame without UDS hop overhead; `go.mod` remains stdlib-only; Alpine zero-CGO build still works when `VOXFLOW_ENABLE_SILERO_ONNX=0`. |
| **Acoustic EOU (Turn Detection)** | **Smart Turn v3.2 CPU int8 ONNX** (`8.3 MB`, Whisper Tiny encoder, pure-NumPy `80x800` Slaney log-Mel in `inference-worker/server.py`) | PyTorch/Transformers runtime; heuristic-only fallback | Zero `torch`/`transformers` dependency in Docker image; CPU latency **P50=57 ms / P95=79 ms / P99=107 ms** well within 150 ms budget; supports 23 languages. |
| **Endpoint Policy** | **`dynamic_prob`** (`internal/arbiter`) mapping `eou_prob` linearly across `[p_lo, p_hi]` into `[w_min, w_max]` + `w_max_digit_ms` (2500 ms) + `TerminalSamples` cap (450 ms) | Fixed silence (`fixed-500ms`); lexical-only (`dynamic_lexical`) | Separates scoring (model) from decision execution (deterministic sample-clock state machine); automatic fallback on inference timeout/degradation. |
| **Text / Terminal Classification** | Pluggable `arbiter.TurnClassifier` seam (Phase 1 default: `LexicalClassifier`) | **Recommended upgrade**: Multilingual Text EOU model (e.g., LiveKit Turn Detector / Qwen2.5-0.5B ONNX) via `text_prob` fusion; **Memory-constrained alternative**: lightweight multilingual classifier/embedder (`multilingual-e5-small` / `mDeBERTa-v3-xnli`, ~100 MB, 10–30 ms) | Text EOU models capture multi-turn conversational context and grammatical completeness beyond discrete keyword/intent classes; lightweight classifiers remain viable when RAM is tight or only discrete farewell/intent detection is needed. |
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

## What is Implemented Today

- `internal/clock`: `Clock` with real and **virtual** implementations (deterministic deadline-ordered virtual timers).
- `internal/audio`: 512-sample/20 ms **re-framer**, 16 s **raw ring**, pooled buffers, WAV IO. Zero-alloc guarded.
- `internal/vad`: tick-batched `Engine`, hysteresis tracker with **acoustic-truth** timestamps and onset tolerance, `energy` RMS+ZCR hiss filter, and in-process **Silero VAD v5** ONNX runner (`internal/vad/silero_onnx.go`, build tag `silero_onnx`).
- `internal/state`: full design 4.6 **transition table** and **`turn_id` / `gen_id`** ID spaces with ingress validators.
- `internal/arbiter`: `Endpoint` (`TextAware`, `ProbAware`) and pluggable `TurnClassifier` strategy factories (`fixed`, `dynamic_lexical`, and `dynamic_prob` with linear `W(p)`, `w_max_digit_ms`, and `TurnClassifier` terminal-phrase cap).
- `internal/inference` & `inference-worker/`: UDS/TCP client with per-request deadline budget (`150 ms`) and Python sidecar supporting `heuristic` and `smart_turn_onnx` (pure-NumPy Whisper log-Mel + ONNX Runtime).
- `internal/chunker`: configurable streaming sentence/clause chunker for low-latency TTS first-chunk emission.
- `internal/config`: zero-dependency layered configuration (`Default()` -> optional JSON file -> env var overrides -> fail-fast `Validate()`), with `Secret` redaction via `slog.LogValuer`.
- `internal/session`: per-call orchestration producing the canonical 5-stage timeline (`s1_endpoint_ms`, `s3_route_ms`, `s4_llm_ttft_ms`, `s4_first_sentence_ms`, `s5_tts_ttfb_ms`, `llm_reasoning_ms`), async `PredictTurn` dispatch (`turn_evaluated` / `inference_degraded` logs), late-continuation handling, `ASRFinal` fallback, `[[END_CALL]]` farewell hangup, and post-playback echo guard.
- `internal/live` & `web/`: WebSocket server + embedded browser client with 15-tap Hann-windowed sinc FIR anti-aliasing resampler (`web/mic-worklet.js`), 16 kHz AudioWorklet player (`web/player-worklet.js`), live language switching, and `client_meta` capability reporting.
- `internal/pacer`: shared 5 ms **hashed timer-wheel** pacer with lateness accounting. Zero-alloc guarded.
- `internal/provider/{deepgram,openai,cartesia}`: real vendor adapters plus clock-driven mocks.
- `internal/telemetry`, `internal/experiment`: event schema (design 6.3), JSONL timelines, **run manifest**, Appendix B defaults with config hash.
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

Requires Go 1.24+. There are no third-party Go dependencies (`go.mod` is stdlib-only).

### Docker Stack (Silero VAD v5 + Smart Turn v3.2 ONNX)

```sh
# 1. Fetch Silero VAD v5 and Smart Turn v3.2 ONNX models into ./models/
./scripts/fetch_models.sh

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

- **Providers**: `DEEPGRAM_API_KEY`, `DEEPGRAM_MODEL` (`nova-3`), `DEEPGRAM_LANGUAGE` (`en-US`), `OPENAI_API_KEY`, `OPENAI_MODEL`, `OPENAI_BASE_URL`, `OPENAI_PROVIDER`, `OPENAI_ENABLE_THINKING`, `CARTESIA_API_KEY`, `CARTESIA_VOICE_ID`, `CARTESIA_MODEL` (`sonic-3`)
- **VAD**: `VOXFLOW_ENABLE_SILERO_ONNX` (`0` | `1`), `VOXFLOW_VAD_STRATEGY` (`energy` | `silero`), `VOXFLOW_SILERO_MODEL_PATH`, `VOXFLOW_MIN_SPEECH_MS` (`128`), `VOXFLOW_VAD_MIN_SILENCE_MS` (`224` default; `128` recommended for Silero), `VOXFLOW_VAD_CENTER_DB` (`-28`)
- **Endpointing (`dynamic_prob` / `dynamic_lexical` / `fixed`)**: `VOXFLOW_ENDPOINT_STRATEGY`, `VOXFLOW_P_HI`, `VOXFLOW_P_LO`, `VOXFLOW_W_MIN_MS`, `VOXFLOW_W_MAX_MS`, `VOXFLOW_W_MAX_DIGIT_MS` (`2500`), `VOXFLOW_FIXED_SILENCE_MS` (`750`), `VOXFLOW_HESITATION_SILENCE_MS` (`1200`), `VOXFLOW_TERMINAL_SILENCE_MS` (`450`)
- **Inference Worker**: `VOXFLOW_INSTALL_ONNX` (`0` | `1`), `INFER_BACKEND` (`heuristic` | `smart_turn_onnx`), `SMART_TURN_MODEL_PATH`, `VOXFLOW_INFER_SOCKET`, `VOXFLOW_INFER_TIMEOUT_MS` (`150`)
- **Server & Logging**: `TZ`, `VOXFLOW_ADDR`, `VOXFLOW_PORT`, `VOXFLOW_MAX_CALLS`, `VOXFLOW_MAX_CALL_MINUTES`, `VOXFLOW_TOKEN`, `VOXFLOW_LOG_LEVEL`, `VOXFLOW_LOG_FORMAT`

### Observability (`log/slog`)

Server logs use Go's standard `log/slog` with pre-bound `call_id` / `turn` / `gen`
attributes, static `snake_case` event names, and strongly typed `slog.Attr`
(enforced via `.golangci.yml`). Key events per call:

- `voxflow_listening`, `call_started`, `client_meta`, `language_switched`, `auto_hangup`, `call_ended`
- `turn_evaluated` (`eou_prob`, `audio_prob`, `text_prob`, `infer_ms`, `queue_ms`, `model_version`), `inference_degraded` (WARN)
- `turn_discarded` (WARN on empty transcript), `turn_committed`, `generation_cancelled` (WARN)
- `llm_timing`, `tts_request_sent`, `tts_first_audio`, `turn_summary`

## Deviations from the Design

1. **`TurnCommitted` event added** to the design 6.3 list; metric definitions in 7.3 (`commit_ts`) need it.
2. **State table**: `Listening + NoSpeechTimeout -> Thinking` added; `Thinking + LateContinuation -> Listening` chosen where the table says "EvaluatingEOU / Listening".
3. **Providers are callback-style** (`sink func(...)`) rather than channels, keeping virtual-clock runs single-threaded and deterministic.
4. **Config is JSON + env vars** (`internal/config`, `config.example.json`, `.env.example`, no YAML dependency).
5. **Server-side ingress resampling is not implemented** (`LoadWAV16k` rejects non-16 kHz WAVs); browser capture resamples client-side via a 15-tap FIR low-pass filter in `web/mic-worklet.js`. Server-side resampling will be needed for 8 kHz telephony.

## Layout

```text
cmd/{server,replay,calibrate,synthpause,llmprobe}   live server, offline runners & calibrator
config.example.json                                 layered JSON configuration template
.env.example                                        Docker Compose environment template
docker-compose.yml / Dockerfile                     two-container stack (Go server + Python worker)
inference-worker/                                   Python UDS worker (Smart Turn v3.2 ONNX + tests)
scripts/                                            voxflow.sh, fetch_models.sh, fetch_eot_bench.py
web/                                                embedded browser test client (AudioWorklet + FIR)
internal/                                           clock audio vad state arbiter session pacer
                                                    provider telemetry experiment replay config live
                                                    ws chunker inference
eval/{schema,dataset,datasets,configs,scorers,calibrate,synth}
bench/                                              Tier-A smoke
proto/                                              inference.proto
.golangci.yml                                       golangci-lint v2 (incl. sloglint) rules
```
