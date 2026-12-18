# voxflow: progress check and next-step plan (2026-12-17)

Repo: github.com/sayhi-captain/voxflow @ `0cccacd` when written (7 commits, 2026-12-16 to 2026-12-17; about 9k lines Go + browser client, stdlib-only). Re-verified at `1365393` (refactor only; vet, race tests and allocation guards still pass).
Reference: `in-call-verification-service-design-v2.md`. Everything below was checked by cloning the repo and running the suites, not just reading the README.

## 1. Where the project actually is

**Verified by running here:** `go vet`, `go test -race ./...` (all packages), zero-alloc guards, `make smoke` (50 sessions, mock providers), `make baseline`, and `node` web tests all pass.

| Design phase | Status | Evidence |
| :-- | :-- | :-- |
| 0 Foundations | Done | Clock (real/virtual/anchored), re-framer, ring, pacer, state machine with `turn_id`/`gen_id`, telemetry + manifest, scorers, replay runner, Tier-A smoke, CI |
| 0+ (not in design) Live path | Done, working | WebSocket + browser client, Deepgram / OpenAI-compatible / Cartesia, lexical endpointing, slog telemetry, layered config |
| 1 Pause vertical slice | About 10% | Only seams and stubs: `silero` and `smart_turn` strategies return `ErrModelNotImplemented`; `proto/inference.proto` exists, no codegen, no `inference-worker/`, no `internal/inference/` |
| 2 to 4 | Not started | No barge-in (mic is muted during playback), no simuser, no Pion, no intent/speculation |

**Important framing:** local calls working means Phase 0+ works. The project's reason to exist (gate G1: do semantic turn models beat fixed silence?) has no real measurement yet. The only baseline is a synthetic tone set (PIR 0.758, response gap P50 548 ms), which the README itself says must not be used to freeze gates.

## 2. Gaps and risks found

1. **Interface seams will not fit Smart Turn.** `arbiter.TurnClassifier.Classify(text string)` and `Endpoint.OnText(text)` are text-only and synchronous. Smart Turn is audio-based, asynchronous, and returns a probability that drives design 4.5 `W(p)`. The Endpoint needs an `OnEOUProb(p, turn_id)`-style input and an async `TurnPredictor` (design 6.1) rather than a text classifier. Do this first, or the model work will be bolted on awkwardly.
2. **Live endpointing is far from the design's latency targets.** Live defaults are 750 ms neutral / 1200 ms hesitation / 450 ms terminal silence, versus design `W_min` 200 ms and `W_max` 1500 ms. The design's fast-path budget (S1 about 230 ms) is unreachable until a probability-driven window exists. Expect S1 of about 750+ ms on neutral turns today.
3. **No dataset and no data capture.** There is no `store_audio`, no per-call WAV recording, no `ReplayASR`/`ReplayTTS`, no record-then-replay (design 4.7, 7.2). The live path is the natural data source but records nothing. Without this, the text arm and `Finalize()` timing cannot be compared reproducibly.
4. **Silero in a stdlib-only repo.** Resolved by ADR 0001: ONNX Runtime via cgo behind a build tag, with crash-handling guardrails.
5. **`eval/calibrate` does not exist**, so thresholds (`p_hi`, `p_lo`, `W_min`, `W_max`) cannot be tuned.
6. **CI gaps:** `.golangci.yml` (including sloglint) and `make web-test` are not run in CI. The smoke run used 1 shard / 2 CPUs and recorded 0 GC cycles, so the GC-pause gate is untested.
7. **Docs drift:** the README deviation list (6 items) is not yet folded back into the design doc; README describes the re-framer as "512-sample/20 ms" (512 samples is 32 ms; 20 ms is the ASR/egress block).
8. **`vad.Model.Probs` has no error return** (found while preparing ADR 0001): an ORT-backed model needs one so failures and watchdog timeouts reach the engine.

## 3. Recommended implementation plan (Phase 1 to Gate G1)

| Slice | Work | Done when |
| :-- | :-- | :-- |
| **1.0 Seams + capture** | New `TurnPredictor` interface and a `dynamic_prob` Endpoint implementing design `W(p)` with hysteresis and `t_trigger`; falls back to `dynamic_lexical` on timeout (`InferenceDegraded`). In parallel: opt-in per-call recording (raw 16 kHz WAV, ASR partials/finals with sample offsets, TTS audio, LLM text) plus `ReplayASR`/`ReplayTTS`. Add the error return to `vad.Model.Probs`. | `W(p)` unit-tested on the virtual clock with a fake predictor; one live call can be replayed deterministically |
| **1.1 Silero VAD (ORT via cgo)** | Adapter behind build tag `ort` per ADR 0001: fixed batch buckets, input validation, watchdog with energy-VAD fallback, golden-vector parity test against reference onnxruntime, ORT version and CPU flags in the manifest. Dockerfile pins ORT and wrapper versions. | Parity passes under `-tags ort`; tick work P99 well under 32 ms; allocation budget test passes |
| **1.2 Inference worker** | `proto` codegen, `inference-worker/` (Python, ORT, micro-batcher, `models.yaml`), `internal/inference/` client with deadlines + circuit breaker, Smart Turn v3 arm. Confirm licence and preprocessing parity (C2, C3), measure per-call CPU on target hardware (C5) | `PredictTurn` round-trips over UDS in a live call; parity within +/-0.02 |
| **1.3 Data + calibration + G1** | Pause set v1 for English and Mandarin (Tier 1): TTS-rendered utterances with controlled pauses (digits, addresses, hesitations) plus a small human set recorded through the browser client. Start at about 100 pause + 100 end-of-turn per language to unblock, grow to 300+300. Build `eval/calibrate` grid search. Compare `fixed` vs `lexical` vs `audio` (+ `fuse_rule`) in replay | G1 report: PIR, response gap, S1 P50/P95 per arm; gates frozen from real numbers; go / revise decision |

Order matters: 1.0 first (everything else plugs into it), then 1.1 and 1.2 can overlap if two people are available, and 1.3 starts collecting data as soon as 1.0 recording works, not after 1.2. Mandarin lexicon segmentation (hesitation counting does not segment Chinese) belongs in 1.0 or 1.3 before Mandarin results are trusted.

### Parallel low-cost items
- Add `golangci-lint` and `make web-test` to CI.
- Smoke with `VOXFLOW_SMOKE_SESSIONS` at 200 on a multi-core box once Silero lands, to exercise GC and shard counts.
- Fold the README deviation list into a design v2.1 changelog.

## 4. Cadence

| Rhythm | What |
| :-- | :-- |
| Daily | Small PRs against `main`; CI (fmt, vet, race, alloc guards) must be green; update the task board |
| Twice a week | 30-minute dogfood session: about 5 recorded live calls with deliberate pauses, digit dictation, and hesitations, in English and Mandarin. Tag cut-offs and slow responses on the timeline; these feed the dataset |
| Weekly (Friday) | Gate review from CI artifacts: PIR, response gap, S1 P50/P95, smoke lateness. Update README status table and this project's docs. Decide go / adjust for next slice |
| Per phase | Gate memo (G1 first), then a short design update before starting the next phase |

## 5. After G1 (outline only)
- **Phase 2:** barge-in is the biggest user-visible gap. Order: echo guard + onset gate, acoustic-only L2 rules with the 450 ms deadline, cancel/fade/flush + `PlayoutAck`, then lexical/embedding signals, simuser DSL, Pion WebRTC last.
- **Phase 3:** risk-classed intents and speculation, only after G2.
- **Phase 4:** Tier A/B load tests on target hardware, batching tuning.
- If G1 fails, revise the arms (for example text-veto fusion) before building any of this.

## 6. Decisions
1. **Resolved 2026-12-17:** Silero runs through ONNX Runtime via cgo, in-process, behind build tag `ort`, with crash-handling guardrails (ADR 0001).
2. Team size and available hours per week: still open (not needed for the plan above, which carries no time estimates).
3. **Resolved 2026-12-17:** audio recording for dataset building is permitted (keep consent text, `store_audio` default `none` outside eval sets, retention TTL).
4. **Resolved 2026-12-17:** Tier 1 languages for G1 are English and Mandarin Chinese. Tier 2 and 3 are defined in ADR 0001.
