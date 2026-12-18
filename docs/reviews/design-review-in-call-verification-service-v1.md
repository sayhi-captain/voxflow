# Design review: In-Call Capability Verification Service (v1)

Date: 2026-12-15
Verdict: **Strong direction, not yet implementation-ready. No repository created.** Fix the blocking items (B1-B6) in a v2 design first.

## What is solid (keep)
- Go orchestration kernel separated from an inference plane; data plane vs control plane separation.
- AEC -> NS -> AGC -> VAD ordering; keeping a raw (un-denoised) audio branch for acoustic turn models.
- Timeout budgets with per-stream fallback; bounded queues; idempotent cleanup.
- Correct note that streaming ASR/TTS should reuse HTTP/2 or gRPC connections, not idle WebSocket pools.
- Honest split between open-loop offline evaluation and closed-loop real-time evaluation.

## Blocking issues (fix before coding)

**B1. `epoch` conflates two lifetimes.** ASR/Turn requests belong to the *user's utterance*; LLM/TTS output belongs to the *agent's response generation*. If a speculative-prefetch cancel (Layer 3) or a backchannel resolution bumps `epoch`, in-flight ASR partials for the user's still-continuing speech get dropped as "stale". Split into `utterance_id` (user side, ASR/Turn/Intent) and `generation_id` (agent side, LLM/TTS), plus a defined rule for which events bump which. Also define the full transition table (e.g. backchannel during `Thinking`, user speech during `EvaluatingEOU`).

**B2. Silero VAD frame size does not match the 20 ms pipeline.** Silero VAD v5 accepts 512 samples at 16 kHz (32 ms) and is stateful (LSTM state). The design says "Silero VAD 20ms frame streaming inference" and routes VAD through a remote, dynamically batched service. Needs: 32 ms re-framing, per-session state handling (Triton sequence batcher or in-process), and a decision on where VAD runs. VAD is ~0.4M params and <1 ms on CPU, so putting a gRPC hop (30-50k RPC/s at 1000 streams) on the most critical per-frame path adds risk for no batching benefit. Recommendation: run VAD in-process (or in a per-core sidecar) and keep the remote plane for Turn/Embedding/Backchannel.

**B3. Inference-plane contract does not match Triton.** Triton speaks the KServe v2 protocol (`ModelInfer` etc.), not the custom `DetectVAD / PredictTurn / ComputeEmbedding / ClassifyBackchannel` service in section 6.2. Either (a) write a custom ONNX Runtime gRPC worker and own the dynamic batching, or (b) use Triton and specify where tokenization / log-mel feature extraction / post-processing live (ensemble, Python backend, or Go). Also, UDS support for Triton's gRPC endpoint is not documented in what I found - verify before relying on it.

**B4. Layer 2 (backchannel vs interruption) leans on text that may not exist yet.** The verification window is 150-250 ms after a 100 ms trigger. Streaming ASR rarely returns a first partial that fast, and ASR often drops "uh-huh"/coughs entirely. A text/embedding classifier will frequently see nothing. Add an acoustic branch (duration, energy contour, non-lexical vocalization detector), define the default action when the window expires with no decision, re-run the classifier as text arrives, and add TTS-echo leakage as an explicit false-barge-in source (critical for SIP, where there is no browser AEC).

**B5. Turn model description matches no single off-the-shelf model.** Section 4.3 feeds the Turn model agent text + ASR partial + raw audio. Pipecat Smart Turn v3 is audio-only (16 kHz, up to 8 s); the open LiveKit EOU model is transcript-text-based. Decide: run both and fuse (state the fusion rule), or pick one for Phase 2 and treat fusion as a later experiment. Note licence differences (Smart Turn BSD-2; LiveKit model has its own licence).

**B6. Latency budget is internally inconsistent and optimistic.**
- Stage upper bounds sum to 700 ms, not the stated 650 ms; stages overlap in places (ASR tail vs Turn) but the table does not say which.
- "5-stage timeline" (goals, Phase 1, web panel) vs a 6-stage table - define the stages once.
- Missing: network RTT, codec packetization, jitter buffer and client playout buffer (typically 100-200+ ms end to end in a browser).
- LLM TTFT 120-200 ms holds only for fast-path / mock / small local models, not a typical cloud LLM. Report budgets per path (fast-path, speculative hit, speculative miss, cold LLM).
- Clarify whether the "150-250 ms tightened window" includes or follows the 120-180 ms trigger silence.

## Important gaps (fix in v2, not necessarily blocking)
1. **No injectable clock.** Offline replay and reproducible comparison need a virtual clock for every silence/verification timer; stress tests need real-time pacing. Not mentioned.
2. **Reproducibility with cloud ASR.** Real ASR partials vary run to run. Add record-and-replay of timestamped ASR/TTS results, not only a deterministic LLM mock.
3. **Played-text truncation accuracy.** Server cannot recall audio already in the client's playout buffer. Need bounded send-ahead, a fade-out on cancel, and client playout-position feedback; otherwise history reconciliation is off by 100-300 ms (about a word).
4. **Irreversible fast-path intents.** "Hang up / not interested / transfer to human" triggered by embedding similarity on partial ASR is not deterministic. Require higher thresholds, a stable-partial rule, or confirmation for irreversible actions.
5. **Outbound pacing.** 20 ms paced output for thousands of streams needs a shared timer wheel / pacer, not per-session tickers. Go GC pauses are rarely the real jitter source; scheduler and timers are.
6. **Per-frame cost claims.** "Zero-copy" does not survive protobuf marshalling over gRPC; batch across sessions on the client side per tick instead of one RPC per session per frame. Dropping oldest *audio* frames toward a stateful VAD/ASR corrupts state - drop inference requests instead.
7. **CGO argument is partly undercut.** libopus (and typical resamplers) need CGO anyway; the real argument is about inference, not CGO per se.
8. **Transport choice left open** (Pion vs LiveKit). Pick one; building SFU-grade jitter/congestion handling on raw Pion is not what this project is verifying.
9. **Multilingual** is mentioned (risk 5) but BGE-small / English-only models are named. Specify multilingual embedding and Turn models.
10. **Privacy** risk says avoid cross-region transfer while using cloud ASR vendors, which receive the audio. Reconcile.

## Evaluation plan gaps
- No acceptance thresholds (concurrency target, hardware, premature-interruption rate, false-barge-in rate, P95 targets).
- Metrics are named but not defined (e.g. what counts as a "premature interruption": agent speech onset followed by user resuming within X s).
- No named datasets. Full-Duplex-Bench (pause handling, backchanneling, turn-taking, user interruption) is a reference point for scenario design and metric definitions; telephony-style data and digit/address dictation sets would still need to be built.
- "AI simulated user sparring" has no design (needs controllable timing, pauses, backchannels, noise injection).

## Scope and phasing
Title says "verification service"; positioning says "high-concurrency calling kernel". Those pull in different directions. The riskiest assumption (do semantic turn + backchannel arbitration actually improve the experience?) is tested in Phases 2-3, after Triton, gRPC, WebRTC and thousand-stream tuning. Suggested reorder:
1. Thin vertical slice: WAV replay + virtual clock + in-process Silero + Smart Turn on CPU + eval harness + fixed-silence baseline. Prove or disprove the pause-handling gain.
2. Add backchannel/interrupt arbitration with acoustic + text branches, Deterministic Mock, closed-loop browser test.
3. Then extract the inference plane, add batching, and do concurrency work against measured per-model cost.
4. Fast-path intents / speculation last.

## Next step
Produce design v2 addressing B1-B6, then scaffold the repository (Go module, `proto/`, `eval/`, replay harness, CI) from v2.
