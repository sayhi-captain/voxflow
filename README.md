# voxflow

In-call capability verification service: a Go full-duplex orchestration kernel
plus an evaluation harness for comparing VAD, turn-detection and barge-in
policies against baselines. Implements *Architecture Design v2: In-Call
Capability Verification Service* (kept in the "AI Call System" project as
`in-call-verification-service-design-v2.md`).

## Status

| Phase | Scope | State |
| :-- | :-- | :-- |
| **0** | Foundations, virtual-clock replay harness, synthetic pause baseline & Tier-A smoke | **completed** |
| **0+** | Live conversation path: WebSocket + browser client (FIR anti-aliasing resampler, AudioWorklet player) + Deepgram / OpenAI-compatible (provider thinking dialect + 400 backoff) / Cartesia + dynamic lexical endpointing + structured `log/slog` telemetry + layered config | **verified end-to-end against real vendors** |
| **1** | Pause handling vertical slice (in-process Silero VAD, Smart Turn worker via `proto/inference.proto`, dynamic L1 window) | **in progress** (strategy interfaces & Phase-1 stubs in place; model inference pending) |
| **2** | Barge-in arbitration (`ClassifyBackchannel`), cancel/fade/flush, simulated user, Pion WebRTC | not started |
| **3** | Intent fast path (`Embed`) and safe speculation | not started |
| **4** | Scale and inference tuning | not started |

### What is implemented today

- `internal/clock`: `Clock` with real and **virtual** implementations (virtual timers fire in deadline order, so replays are deterministic).
- `internal/audio`: 512-sample/20 ms **re-framer**, 16 s **raw ring**, pooled buffers, WAV IO. Zero-alloc guarded.
- `internal/vad`: tick-batched `Engine`, hysteresis tracker with **acoustic-truth** timestamps and onset tolerance, plus the `vad.Model` **strategy factory** (`energy` RMS+ZCR hiss filter active; `silero` Phase-1 stub ready).
- `internal/state`: full design 4.6 **transition table** (every row tested) and the **`turn_id` / `gen_id`** ID spaces with ingress validators.
- `internal/arbiter`: `Endpoint` and `TurnClassifier` **strategy factories** (`fixed`, `dynamic_lexical` with configurable hesitation/terminal lists & farewell suffix matching active; `smart_turn` Phase-1 stub ready).
- `internal/chunker`: configurable streaming sentence/clause chunker for low-latency TTS first-chunk emission.
- `internal/config`: zero-dependency layered configuration (`Default()` -> optional JSON file with `DisallowUnknownFields` -> env var overrides -> fail-fast `Validate()`), with `Secret` redaction via `slog.LogValuer`.
- `internal/session`: per-call orchestration producing the canonical 5-stage timeline (`s1_endpoint_ms`, `s3_route_ms`, `s4_llm_ttft_ms`, `s4_first_sentence_ms`, `s5_tts_ttfb_ms`, `llm_reasoning_ms`), late-continuation handling, `ASRFinal` endpointing fallback, `[[END_CALL]]` farewell hangup, and post-playback echo guard.
- `internal/live` & `web/`: WebSocket server + embedded browser client with 15-tap Hann-windowed sinc FIR anti-aliasing resampler (`web/mic-worklet.js`), 16 kHz AudioWorklet player (`web/player-worklet.js`), live language switching, and `client_meta` capability reporting.
- `internal/pacer`: shared 5 ms **hashed timer-wheel** pacer with lateness accounting. Zero-alloc guarded.
- `internal/provider/{deepgram,openai,cartesia}`: real vendor adapters (Deepgram streaming ASR, OpenAI-compatible streaming LLM with dialect-aware thinking control and HTTP 400 automatic backoff, Cartesia streaming TTS) plus clock-driven mocks.
- `internal/telemetry`, `internal/experiment`: event schema (design 6.3), JSONL timelines, **run manifest**, Appendix B defaults with config hash.
- `eval/`: annotation schema + guide, dataset manifests with content hash, scorers (PIR, Response Gap, excess wait, FBR, interruption recall), seeded synthetic pause set.
- `cmd/replay`, `cmd/synthpause`, `cmd/llmprobe`, `bench/`: WAV replay runner, data generator, LLM latency probe, Tier-A smoke test.
- `proto/inference.proto`: the design 6.2 worker contract (`PredictTurn`, `ClassifyBackchannel`, `Embed`; no generated code until Phase 1).

## Quick start

```sh
make            # gofmt check, vet, race tests
make bench-allocs
make baseline   # synthetic pause set + fixed-500 ms baseline (PIR, response gap)
make smoke      # Tier-A smoke: N sessions, mock providers, real clock
make web-test   # node --test for browser PCM/resampling/buffering logic
```

`make baseline` writes `out/baseline-fixed500/{scores.json,run_manifest.json,timelines/*.jsonl}`.
Try other windows with `go run ./cmd/replay -dataset out/pause-set/manifest.json -fixed-ms 800`.

Requires Go 1.24+. There are no third-party Go dependencies (`go.mod` is stdlib-only).

## Live conversations (browser)

The live path runs end-to-end against real Deepgram (ASR), OpenAI-compatible
(LLM), and Cartesia (TTS) using the **energy+ZCR VAD** and **dynamic lexical
endpointing** strategies (750 ms base, 1200 ms hesitation, 450 ms terminal).
**No barge-in yet** (Phase 2): while the agent is speaking, microphone audio is
muted to silence before ASR/VAD so speaker echo does not pollute the next turn.

### Layered configuration

Configuration follows Go 12-Factor layering (highest precedence wins):

1. Compiled-in defaults (`internal/config.Default()`)
2. Optional JSON config file via `-config path/to/config.json` or `VOXFLOW_CONFIG` (parsed strictly with `DisallowUnknownFields`; see `config.example.json`)
3. Environment variables (API keys and `VOXFLOW_TOKEN` are **env-only** and never serialized to JSON or plaintext logs)
4. Startup fail-fast validation (`Config.Validate()`)

```sh
# Required credentials (env-only)
export DEEPGRAM_API_KEY=...
export OPENAI_API_KEY=...
export OPENAI_MODEL=...              # required, deliberately has no default
export CARTESIA_API_KEY=...
export CARTESIA_VOICE_ID=...

# Optional: load tuned non-secret settings from JSON
cp config.example.json config.local.json
go run ./cmd/server -config config.local.json
# open 127.0.0.1:8080 in your browser and press "Start call"
```

Key environment overrides (all optional unless marked required above):

- Providers: `DEEPGRAM_MODEL` (`nova-3`), `DEEPGRAM_LANGUAGE` (`en-US`), `DEEPGRAM_URL`, `OPENAI_BASE_URL`, `OPENAI_PROVIDER` (`auto`/`openai`/`thinking_obj`/`enable_thinking`/`reasoning_effort`/`none`), `OPENAI_ENABLE_THINKING` (`false`), `OPENAI_ALLOW_COMPRESSION` (`false`), `OPENAI_EXTRA_BODY`, `CARTESIA_MODEL` (`sonic-3`), `CARTESIA_VERSION`, `CARTESIA_URL`
- Strategies: `VOXFLOW_VAD_STRATEGY` (`energy` | `silero` [Phase-1 stub]), `VOXFLOW_ENDPOINT_STRATEGY` (`dynamic_lexical` | `fixed` | `smart_turn` [Phase-1 stub])
- VAD & Endpointing: `VOXFLOW_MIN_SPEECH_MS` (`128`), `VOXFLOW_VAD_MIN_SILENCE_MS` (`224`), `VOXFLOW_VAD_CENTER_DB` (`-28`), `VOXFLOW_FIXED_SILENCE_MS` (`750`), `VOXFLOW_HESITATION_SILENCE_MS` (`1200`), `VOXFLOW_TERMINAL_SILENCE_MS` (`450`)
- Server & Logging: `VOXFLOW_ADDR` (`127.0.0.1:8080`), `VOXFLOW_MAX_CALLS` (`2`), `VOXFLOW_MAX_CALL_MINUTES` (`10`), `VOXFLOW_MAX_SILENCE_TIMEOUTS` (`3`), `VOXFLOW_SYSTEM_PROMPT`, `VOXFLOW_TOKEN`, `VOXFLOW_LOG_LEVEL` (`info`), `VOXFLOW_LOG_FORMAT` (`text` | `json`)

`localhost` counts as a secure context, so the microphone works over plain
HTTP there. For any other host you need HTTPS in front (the server speaks plain
HTTP) and should set `VOXFLOW_TOKEN` (clients pass `?token=`); the server warns
if it is bound to a non-loopback address without one. `/ws` rejects cross-origin
upgrades by default.

### Strategy seams for Phase 1+ model upgrades

| Capability | Interface / Factory | Current Local Strategy (Default) | Planned Model Strategy (Stub / Roadmap) |
| :-- | :-- | :-- | :-- |
| **VAD & Noise Filtering** | `vad.Model` / `vad.NewModel` | `energy` (`EnergyModel`: RMS sigmoid + ZCR hiss attenuation) | `silero` (Phase 1 in-process Silero VAD; stub returns `ErrModelNotImplemented`) |
| **Turn Completeness / Hesitation / Terminal** | `arbiter.Endpoint` & `arbiter.TurnClassifier` / `arbiter.NewEndpoint` | `dynamic_lexical` (`LexicalClassifier`: configurable hesitation words, terminal phrases & farewell suffix matching) or `fixed` | `smart_turn` (Phase 1 `PredictTurn` gRPC/UDS worker; stub returns `ErrModelNotImplemented`) |
| **Backchannel / Barge-in** | Planned in Phase 2 | Not enabled (half-duplex mute during playback) | `ClassifyBackchannel` (`proto/inference.proto`) |
| **Intent Fast Path** | Planned in Phase 3 | Direct LLM generation | `Embed` (`proto/inference.proto`) |

### Observability (`log/slog`)

Server logs use Go's standard `log/slog` with pre-bound `call_id` / `turn` / `gen`
attributes, static `snake_case` event names, and strongly typed `slog.Attr`
(enforced via `.golangci.yml`). Key events per call:

- `voxflow_listening`: effective strategies, VAD/endpointing params, provider models, `config_hash`
- `call_started`, `client_meta`, `language_switched`, `auto_hangup`, `call_ended`
- `turn_discarded` (WARN on empty transcript), `turn_committed`, `generation_cancelled` (WARN)
- `llm_timing` (`dialect`, `thinking_param`, `reused_conn`, `headers_ms`, `reasoning_ms`, `first_token_ms`, `total_ms`)
- `tts_request_sent` (`s4_first_sentence_ms` on chunk 0), `tts_first_audio` (`s5_tts_ttfb_ms`, `e2e_ms`), `turn_summary`

Wire protocol (`/ws`): client sends binary PCM16LE mono 16 kHz plus JSON
`client_meta`, `set_language`, and `hangup`; server sends binary 20 ms PCM16
frames (640 bytes) plus JSON `ready`, `transcript`, `event`, `language`,
`call_end`, and `error` messages.

Latency probing: `go run ./cmd/llmprobe -models a,b -n 4 -encodings` measures
model latency (`headers`, `first_token`, `total`) outside a call. By default
the LLM stream sends `Accept-Encoding: identity` so CDNs cannot buffer
compressed SSE chunks.

### Verification status

- **Verified end-to-end**: real browser microphone -> FIR resampler -> WebSocket -> Deepgram (`nova-3`) -> OpenAI-compatible LLM -> Cartesia streaming TTS -> AudioWorklet playback, including multi-turn conversation and `[[END_CALL]]` auto-hangup.
- **Verified in automated tests**: `go vet ./...`, `go test -race ./...` (transport, config layering, VAD/endpointing strategies, session state machine, chunking, provider wire adapters), and `node --test web/*.test.js`.
- Cost: every live call streams to three paid APIs. Calls are capped by `VOXFLOW_MAX_CALLS` and `VOXFLOW_MAX_CALL_MINUTES`.

`internal/ws` is a small stdlib-only RFC 6455 implementation kept to maintain
zero third-party Go dependencies; it can be swapped behind the same interface
when external dependencies are introduced in Phase 1+.

## Reading the Phase 0 numbers honestly

- The pause set is **synthetic** (tones with controlled pauses). It proves the
  plumbing and gives a regression baseline; it must not be used to freeze the
  G1 gate. Replace with human/TTS recordings per design 7.4.
- The baseline has **no barge-in** (Phase 2). If the agent replies inside a
  pause, it keeps talking while the user continues, so a few response gaps
  after a premature reply are inflated. Medians are unaffected.
- `make smoke` reports tick and pacer lateness but, at its default allocation
  rate, **no GC cycle runs**, so the GC-pause gate is not yet exercised. It is
  a smoke test on whatever machine runs it; Tier-A numbers need the 16 vCPU
  target host.
- VAD is currently the `energy` strategy, not Silero. Its quantization (<= 32 ms
  plus hangover) is part of the measured S1.

## Deviations from the design (for the design owner)

1. **`TurnCommitted` event added** to the design 6.3 list; metric definitions in 7.3 (`commit_ts`) need it.
2. **State table**: `Listening + NoSpeechTimeout -> Thinking` added (the written table only has it from `EvaluatingEOU`, unreachable for a user who never speaks); `Thinking + LateContinuation -> Listening` chosen where the table says "EvaluatingEOU / Listening".
3. **Providers are callback-style** (`sink func(...)`) rather than channels, so virtual-clock runs stay single-threaded and deterministic. Real providers call `sink` from their reader goroutine.
4. **Config is JSON + env vars** (`internal/config`, `config.example.json`, no YAML dependency); `models.yaml` and the simuser scenario DSL arrive with the phases that need them.
5. Late continuation is only reachable when generation is slower than one 32 ms VAD tick (cold-LLM path). With the 25 ms fast path, audio is out before the next tick can report that the user resumed.
6. Server-side ingress **resampling is not implemented** (`LoadWAV16k` rejects non-16 kHz WAVs); browser capture resamples client-side via a 15-tap FIR low-pass filter in `web/mic-worklet.js`. Server-side resampling is still needed for the 8 kHz telephony variant.

## Layout

```text
cmd/{replay,synthpause,llmprobe}   offline runners & latency probe
cmd/server                         live calls (WebSocket + browser client)
config.example.json                layered JSON configuration template
web/                               embedded browser test client (AudioWorklet + FIR resampler)
internal/                          clock audio vad state arbiter session pacer provider telemetry
                                   experiment replay config live ws chunker
                                   provider/{deepgram,openai,cartesia}
eval/{schema,dataset,datasets,scorers,synth}
bench/                             Tier-A smoke
proto/                             inference.proto
.golangci.yml                      golangci-lint v2 (incl. sloglint) rules
```

Directories for later phases (`transport/` (Pion), `inference/`, `inference-worker/`, `deploy/`, `eval/simuser`, `eval/calibrate`) are created when their code lands.
