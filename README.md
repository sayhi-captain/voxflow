# voxflow

In-call capability verification service: a Go full-duplex orchestration kernel
plus an evaluation harness for comparing VAD, turn-detection and barge-in
policies against baselines. Implements *Architecture Design v2: In-Call
Capability Verification Service* (kept in the "AI Call System" project as
`in-call-verification-service-design-v2.md`).

## Status

| Phase | Scope | State |
| :-- | :-- | :-- |
| **0** | Foundations and baselines | **implemented** (this tree) |
| 0+ | Live conversation path: WebSocket + browser client + Deepgram / OpenAI / Cartesia on the fixed 500 ms arm | **implemented, not yet run against the real vendors** |
| 1 | Pause handling vertical slice (Silero VAD, Smart Turn worker, dynamic L1 window) | not started |
| 2 | Barge-in arbitration, cancel/fade/flush, web client, simulated user, Pion WebRTC | not started |
| 3 | Intent fast path and safe speculation | not started |
| 4 | Scale and inference tuning | not started |

### What Phase 0 contains

- `internal/clock`: `Clock` with real and **virtual** implementations (virtual timers fire in deadline order, so replays are deterministic).
- `internal/audio`: 512-sample/20 ms **re-framer**, 16 s **raw ring**, pooled buffers, WAV IO. Zero-alloc guarded.
- `internal/vad`: tick-batched `Engine` seam, hysteresis tracker with **acoustic-truth** timestamps, pure-Go energy/ZCR fallback model.
- `internal/state`: full design 4.6 **transition table** (every row tested) and the **`turn_id` / `gen_id`** ID spaces with ingress validators.
- `internal/arbiter`: `Endpoint` seam and the fixed-silence baseline arm.
- `internal/session`: per-call orchestration producing the canonical 5-stage timeline with mock providers, including late-continuation.
- `internal/pacer`: shared 5 ms **hashed timer-wheel** pacer with lateness accounting. Zero-alloc guarded.
- `internal/provider`: ASR/LLM/TTS seams, clock-driven mocks.
- `internal/telemetry`, `internal/experiment`: event schema (design 6.3), JSONL timelines, **run manifest**, Appendix B defaults with config hash.
- `eval/`: annotation schema + guide, dataset manifests with content hash, scorers (PIR, Response Gap, excess wait, FBR, interruption recall), seeded synthetic pause set.
- `cmd/replay`, `cmd/synthpause`, `bench/`: WAV replay runner, data generator, Tier-A smoke test.
- `proto/inference.proto`: the design 6.2 worker contract (no generated code until Phase 1).

## Quick start

```sh
make            # gofmt check, vet, race tests
make bench-allocs
make baseline   # synthetic pause set + fixed-500 ms baseline (PIR, response gap)
make smoke      # Tier-A smoke: N sessions, mock providers, real clock
```

`make baseline` writes `out/baseline-fixed500/{scores.json,run_manifest.json,timelines/*.jsonl}`.
Try other windows with `go run ./cmd/replay -dataset out/pause-set/manifest.json -fixed-ms 800`.

Requires Go 1.24+. There are no third-party dependencies yet.

## Live conversations (browser)

A minimal path to talk to the agent so the project can be exercised end to end
before the call-optimization phase. It uses the **fixed 500 ms silence arm**
with the energy VAD: no Silero, no Smart Turn, no dynamic pause window and
**no barge-in** (the agent ignores speech while it is talking; use headphones).

```sh
export DEEPGRAM_API_KEY=...          # ASR, nova-3 by default (DEEPGRAM_MODEL, DEEPGRAM_LANGUAGE)
export OPENAI_API_KEY=...            # LLM, chat completions, streaming
export OPENAI_MODEL=...              # required, deliberately has no default
export CARTESIA_API_KEY=...          # TTS
export CARTESIA_VOICE_ID=...         # required
# optional: CARTESIA_MODEL (sonic-3), CARTESIA_VERSION, OPENAI_BASE_URL,
#   VOXFLOW_ADDR (127.0.0.1:8080), VOXFLOW_FIXED_SILENCE_MS (500),
#   VOXFLOW_MIN_SPEECH_MS (96), VOXFLOW_MAX_CALLS (2), VOXFLOW_MAX_CALL_MINUTES (10),
#   VOXFLOW_SYSTEM_PROMPT, VOXFLOW_TOKEN
go run ./cmd/server
# open http://127.0.0.1:8080 and press "Start call"
```

`localhost` counts as a secure context, so the microphone works over plain
HTTP there. For any other host you need HTTPS in front (the server speaks plain
HTTP) and should set `VOXFLOW_TOKEN` (clients pass `?token=`); the server warns
if it is bound to a non-loopback address without one. `/ws` rejects cross-origin
upgrades by default.

Wire protocol (`/ws`): client sends binary PCM16LE mono 16 kHz and `{"type":"hangup"}`;
server sends binary 20 ms PCM16 frames (640 bytes) plus JSON `ready`, `transcript`,
`event` (the telemetry timeline) and `error` messages. Transcripts travel in
timeline payloads and over the socket, so treat logs and recordings of live
calls as containing user speech.

`VOXFLOW_MIN_SPEECH_MS` (default 96) is the speech-onset confirmation: audio must
stay above the VAD threshold for that long before the user counts as talking.
Without it, a keyboard click or mouth noise during the reply delay is read as
the user resuming, the pending reply is cancelled, and the same text is
re-committed 500 ms later in a loop (seen on the first real run). Provider
failures are logged by the server (`inference degraded`) and shown in the
transcript panel.

Latency: each reply logs `llm timing` (`reused_conn`, `connect_ms`, `headers_ms`,
`first_token_ms`). If `first_token_ms` is large while `reused_conn=true` and
`connect_ms=0`, the delay is the model/provider, not this server: try a smaller
non-reasoning model (on Groq, `llama-3.1-8b-instant`; check the console for
current names). The LLM and TTS connections are opened when the call starts.
`go run ./cmd/llmprobe -models a,b -n 4 -encodings` measures model latency
(headers, first token, total) outside a call, e.g. to compare Groq models or
providers by changing `OPENAI_BASE_URL`; the LLM stream requests
`Accept-Encoding: identity` so a CDN cannot hold compressed chunks back.
Agent audio plays through an AudioWorklet on a 16 kHz context
(`web/player-worklet.js`); `make web-test` runs the node tests for the client's
PCM and buffering logic.

What has and has not been verified:

- Verified: the transport, session wiring, chunking, history, failure recovery
  and teardown against in-process fake providers and a real WebSocket client
  (`go test -race ./internal/live ./internal/session ./internal/provider/...`).
- **Not verified**: any of the three vendor adapters against the real
  services. The build sandbox cannot open WebSockets to them, so each adapter
  is tested only against a local fake server written from the vendor docs.
  Details I could not confirm: Cartesia's version header/parameter and closing a
  context with an empty final transcript; the OpenAI streaming request fields
  (written from memory, the docs page did not show them). Expect to fix small
  wire-format issues on first contact. Deepgram's listen parameters and result
  fields were checked against its API reference.
- The browser client was syntax-checked only, not driven in a browser.
- Cost: every call streams to three paid APIs. Calls are capped by
  `VOXFLOW_MAX_CALLS` and `VOXFLOW_MAX_CALL_MINUTES`.

`internal/ws` is a small stdlib-only RFC 6455 implementation. It exists because
third-party Go modules could not be fetched where this was built; it has no
extensions, compression or proxy support, and can be swapped for a library
behind the same handful of methods once modules are reachable. The same
constraint is why the project has no dependencies.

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
- VAD is the energy fallback, not Silero. Its quantization (<= 32 ms plus the
  64 ms hangover) is part of the measured S1.

## Deviations from the design (for the design owner)

1. **`TurnCommitted` event added** to the design 6.3 list; metric definitions in 7.3 (`commit_ts`) need it.
2. **State table**: `Listening + NoSpeechTimeout -> Thinking` added (the written table only has it from `EvaluatingEOU`, unreachable for a user who never speaks); `Thinking + LateContinuation -> Listening` chosen where the table says "EvaluatingEOU / Listening".
3. **Providers are callback-style** (`sink func(...)`) rather than channels, so virtual-clock runs stay single-threaded and deterministic. Real providers call `sink` from their reader goroutine.
4. **Config is JSON** for now (no YAML dependency); `models.yaml` and the simuser scenario DSL arrive with the phases that need them.
5. Late continuation is only reachable when generation is slower than one 32 ms VAD tick (cold-LLM path). With the 25 ms fast path, audio is out before the next tick can report that the user resumed.
6. Ingress **resampling is not implemented**; `LoadWAV16k` rejects non-16 kHz input rather than silently degrading audio models. Needed for the 8 kHz telephony variant.

## Layout

```text
cmd/{replay,synthpause}    runners
cmd/server                 live calls (WebSocket + browser client)
web/                       embedded browser test client
internal/                  clock audio vad state arbiter session pacer provider telemetry experiment replay
                           live ws chunker provider/{deepgram,openai,cartesia}
eval/{schema,dataset,datasets,scorers,synth}
bench/                     Tier-A smoke
proto/                     inference.proto
```

Directories for later phases (`transport/` (Pion), `inference/`, `inference-worker/`, `deploy/`, `eval/simuser`, `eval/calibrate`) are created when their code lands.
