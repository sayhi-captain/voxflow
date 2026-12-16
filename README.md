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
internal/                  clock audio vad state arbiter session pacer provider telemetry experiment replay
eval/{schema,dataset,datasets,scorers,synth}
bench/                     Tier-A smoke
proto/                     inference.proto
```

Directories for later phases (`transport/`, `inference/`, `inference-worker/`, `web/`, `deploy/`, `eval/simuser`, `eval/calibrate`) are created when their code lands.
