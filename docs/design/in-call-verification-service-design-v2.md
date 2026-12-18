# Architecture Design v2: In-Call Capability Verification Service

Status: implementation-ready draft (supersedes v1). All numeric targets are **initial hypotheses** to be confirmed by the Phase 0 baseline benchmark and then frozen as gates.

---

## 0. What changed from v1

| # | v1 problem | v2 decision | Section |
| :-- | :-- | :-- | :-- |
| B1 | `epoch` mixed user-side and agent-side lifetimes | Two ID spaces: `turn_id` (user side) and `gen_id` (agent side); explicit transition table | 4.6 |
| B2 | Silero VAD assumed 20 ms frames and remote batching | 32 ms / 512-sample re-framing, stateful, **in-process, tick-batched** | 4.2 |
| B3 | Custom gRPC contract did not match Triton | Own ONNX Runtime inference worker (UDS gRPC, own micro-batcher); Triton becomes an optional adapter | 4.3 |
| B4 | Backchannel classifier depended on ASR text that may not exist in time | Three-signal arbitration (acoustic + lexical + duration), deadline policy, echo guard | 4.5 (Layer 2) |
| B5 | Turn model inputs matched no single model | Audio turn model and text turn model as separate arms plus a fusion experiment | 4.4 |
| B6 | Latency budget inconsistent | One canonical 5-stage server timeline, per-path budgets, client stage reported separately | 5 |
| G | Clock, replay, truncation, irreversible intents, pacing, backpressure, transport, multilingual, privacy | Addressed individually | 4.1, 4.5, 4.7, 4.8, 7, 11 |
| E | No thresholds, undefined metrics, no datasets, no simulated user | Metric definitions, dataset plan, simulated-user spec, phase gates | 7 |
| S | Verification vs. kernel scope conflict; risky assumption tested last | Verification is primary; vertical slice first; scale work later | 1, 9 |

Appendix A maps every review item to its fix.

---

## 1. Background & Positioning

In real-time AI voice calls, the feeling of "talking to a person" depends on a handful of in-call micro-behaviors: **understanding pauses, not cutting the user off, not being cut off by backchannels or noise, and answering quickly**.

This is a **greenfield, independent application** (no coupling to legacy engines, CRM, billing or old media gateways). Its priorities, in order:

1. **Verification platform (primary).** Make it cheap, reproducible and measurable to compare local small models and arbitration policies (VAD, turn detection, backchannel classification, embedding/intent, optional denoise) against baselines.
2. **Real-time calling kernel (secondary, but real).** A Go full-duplex orchestration core that is good enough to run the verification closed-loop under realistic concurrency, not a production telephony platform.

Design consequence: every choice below favors *reproducibility and parity with reference implementations* first, and raw throughput second. Scale work is scheduled after the core hypotheses are tested (Section 9).

---

## 2. Goals, Non-Goals, Acceptance Criteria

### 2.1 Goals
1. **Pause understanding**: separate "thinking/dictating pause" from "end of turn" and adapt the wait window.
2. **Barge-in robustness**: distinguish backchannel / noise / echo from genuine interruption; cancel playback quickly and reconcile history correctly.
3. **Fast, safe intent handling**: fast-path replies and speculative prefetch without irreversible side effects.
4. **Reproducible verification**: identical inputs produce comparable outputs across model versions and policies (virtual clock, record/replay, run manifests).
5. **Stable concurrency**: predictable 20 ms-class frame pacing under load, with bounded queues and graceful degradation.

### 2.2 Non-Goals
- Traffic mirroring, canary takeover or legacy protocol compatibility.
- Many cloud ASR/TTS vendor adapters (one ASR, one TTS, one LLM adapter plus mocks/replay).
- Outbound scheduling, CRM/ticketing/billing, enterprise multi-tenant permissions.
- Production-grade SIP/PSTN carrier features (SIP is an optional Phase 5 test input).

### 2.3 Acceptance criteria (initial hypotheses; frozen after Phase 0)

| Area | Metric | Initial gate |
| :-- | :-- | :-- |
| Pause handling (G1) | Premature Interruption Rate vs fixed-silence 500 ms baseline | relative reduction >= 50% with median response gap no worse than baseline + 100 ms |
| Barge-in (G2) | False Barge-in Rate on backchannel/noise set | <= 5% |
| Barge-in (G2) | Genuine Interruption Recall | >= 90% |
| Barge-in (G2) | Server cancel decision (onset to cancel issued), P95 | <= 450 ms |
| Barge-in (G2) | Cancel to silence at client (web test client), P95 | <= 250 ms |
| Intent (G3) | Speculation: wasted-generation ratio | reported; budgeted per node |
| Concurrency Tier A (G4) | 200 concurrent streams, 16 vCPU, no GPU, mock providers | tick lateness P99 < 5 ms; GC pause P99 < 1 ms; 0 audio gaps; CPU < 70% |
| Concurrency Tier B (G4) | 1000 concurrent streams, 64 vCPU (+ GPU if needed for models) | same latency/jitter gates; inference degrade rate < 0.1% at steady state |
| Perceived latency | Fast-path P50 / speculative-hit P50 (browser WebRTC) | <= 450 ms / <= 600 ms |

---

## 3. Overall Architecture

```text
   [WebSocket (Phase 1) / WebRTC via Pion (Phase 2+) / Offline WAV Replay / Optional SIP gateway (Phase 5)]
                               |
                               |  10-60 ms codec frames -> normalized to 16 kHz PCM16 mono, sample-clock timestamps
                               v
+---------------------------------------------------------------------------------+
|                 Go Orchestration Kernel (edge + control)                        |
|                                                                                 |
|  Re-framer -> Raw Ring (16 s) --+--> ASR branch (optional NS) -> Streaming ASR  |
|                                 |                                               |
|  +----------------------------+ |    +-------------------------------+          |
|  | In-process Fast Plane      |<+    | Full-Duplex Turn State Machine|          |
|  | Silero VAD v5 (32 ms tick, |----->| turn_id (user) / gen_id (agent)|          |
|  | per-shard batched, stateful)|     +---------------+---------------+          |
|  +----------------------------+                      |                          |
|                                      +---------------v---------------+          |
|   Clock (real | virtual)             | 3-Layer Arbiter               |          |
|                                      | L1 Dynamic pause (EOU)        |          |
|   Pacer (shared timer wheel)  <----- | L2 Backchannel/interrupt      |          |
|   TTS playout queue + cancel         | L3 Intent fast-path/speculate |          |
|   Providers: ASR / LLM / TTS / Mock / Replay  +-------------+---------------+   |
+----------------------------------------------------------------|----------------+
                                                                 | gRPC over UDS (event-driven, hundreds of req/s, not per frame)
                                                                 v
+---------------------------------------------------------------------------------+
|        Inference Worker (Python, onnxruntime, multi-process, own micro-batcher) |
|  Turn-audio (Smart Turn)  | Turn-text (EOU)  | Embedding | Backchannel head     |
|  Model registry + versions + hot reload + deadline-aware queues                 |
|  (optional adapter: Triton via KServe protocol for GPU scale-out)               |
+---------------------------------------------------------------------------------+
```

### 3.1 Placement rule (what runs where)

The v1 rationale for out-of-process inference (cross-session batching, isolation from the Go scheduler, swap without recompiling) is right for *some* models and wrong for others. v2 uses an explicit rule:

| Condition | Placement |
| :-- | :-- |
| Per-frame, stateful, < 1 ms per call (Silero VAD, optional energy/WebRTC-style fallback VAD) | **In-process**, sharded worker goroutines, batched once per 32 ms tick |
| Event-driven (fires on pause/onset/partial change), 5-100 ms per call, benefits from batching or model-specific preprocessing (Turn, Embedding, Backchannel) | **Inference worker** over UDS gRPC |
| Anything stateless and trivial (rules, lexicons, energy gates) | In-process |

Honest note on CGO: libopus (and most resamplers) need CGO regardless, so the criterion is not "no CGO". The criterion is **bounded, sub-millisecond, per-tick in-process calls only**; anything slower or cross-session-batched goes out of process.

### 3.2 Data plane vs control plane

- **Data plane**: audio frames carry only a compact header (`sess uint32`, `seq uint64`, `pts_samples int64`, `rate`) and move through bounded rings with `sync.Pool` buffers. No per-frame JSON, no per-frame event-bus objects.
- **Control plane**: low-frequency typed events (Section 6.3) drive the state machine and are persisted as the timeline.
- Zero-copy applies **inside the Go process**. Crossing to the inference worker serializes (protobuf) by design; that is acceptable because remote calls are event-driven and carry at most one utterance of audio (<= 8 s, <= 256 KB as PCM16).

---

## 4. Core Module Design

### 4.1 Audio data plane & DSP

1. **Sample clock is the source of truth.** All timestamps are `pts_samples` at 16 kHz. Wall-clock is used only for pacing. This removes ambiguity when frames arrive in 10/20/40/60 ms packets and VAD runs at 32 ms.
2. **Ingress normalization**: codec decode + resample to **16 kHz / PCM16 / mono** at the edge (WebRTC 48 kHz Opus, SIP 8 kHz G.711). Audio models that expect 16 kHz (e.g. Smart Turn) silently degrade on 8 kHz input, so upsampling at ingress is mandatory, never deferred to models.
3. **Re-framer**: converts arbitrary packet sizes into 512-sample (32 ms) blocks for VAD and 20 ms blocks for ASR/egress.
4. **DSP order** (unchanged and still binding): `uplink (+ downlink TTS reference) -> AEC -> NS -> AGC -> VAD`. Non-linear NS before AEC is prohibited. In browser/WebRTC mode, 3A runs on the client; the server does not attempt linear AEC.
5. **Raw branch preserved**: a 16 s raw (un-denoised) ring per session (about 0.5 MB/session; 1000 sessions about 0.5 GB). The audio turn model consumes raw audio; only the ASR path may apply optional NS per experiment config.
6. **Echo guard (new)**: while the agent is speaking, uplink onsets are checked against the downlink TTS reference: if the normalized correlation of uplink features with the delayed reference (search window +/- 300 ms) exceeds `echo.corr_threshold` and uplink energy is not significantly above the expected residual, the onset is tagged `echo_suspect` and does not enter `InterruptPending`. Mandatory for SIP (no browser AEC); validated by a CI scenario that loops TTS audio back into the uplink.
7. **Backpressure policy by queue type** (replaces v1 "drop oldest frame" everywhere):

| Queue | Policy |
| :-- | :-- |
| Toward VAD | Never drop. If a tick is late, hold the last decision, emit `VADLag`, mark run quality `degraded` |
| Toward ASR (bounded 2 s) | On overflow, drop the oldest *whole chunk*, emit `AudioDropped{ms}`, mark run `degraded` (stateful recognizers tolerate gaps poorly, so degraded runs are excluded from accuracy comparisons) |
| Toward inference worker | Drop the *request* (deadline expired / queue full), never the audio; stream falls back per Section 4.3 |
| Egress (TTS to pacer) | Bounded send-ahead (default 100 ms); producer blocks, never grows unbounded |

8. **Outbound pacing (new)**: a small number of shared pacers (one per core) using a hashed timer wheel (5 ms resolution) emit due 20 ms frames for many sessions. Per-session tickers are prohibited at scale.
9. **Jitter/GC reality**: Go GC pauses are typically sub-millisecond; the real jitter risks are scheduler latency and timers. CI tracks `frame_tick_lateness` (P50/P99), GC pause (P99), and hot-path allocations (`allocs/op == 0` benchmarks for re-framer, ring, pacer).

### 4.2 In-process Fast Plane (VAD)

- **Model**: Silero VAD v5 (ONNX), 16 kHz, **512-sample (32 ms) windows**, stateful (LSTM state carried per session; context of 64 samples prepended).
- **Execution**: sessions are hashed to `N` shards (default `cores/4`). Each shard goroutine, once per 32 ms tick, gathers one block per active session and runs a **single batched ONNX call** (the exported model exposes a batch dimension; verify against the chosen export) or falls back to sequential calls. Per-session state lives in Go-owned buffers.
- **Outputs**: speech probability, plus hysteresis (`pos_threshold`, `neg_threshold`) and `min_silence` hangover producing `VADSpeechStart` / `VADSpeechEnd`. **Event timestamps are corrected to acoustic truth**: `speech_end_ts = last_speech_block_end`, not the decision time. All latency metrics reference acoustic truth.
- **Fallback VAD**: a pure-Go energy + zero-crossing VAD (and optionally a WebRTC-VAD-style detector) used when the ONNX engine fails to load or a shard is unhealthy; selectable as an experiment arm.
- **Why not remote**: it would add 30-50k RPC/s at 1000 streams on the most critical path for no batching benefit, and creates a single failure domain for every call.

### 4.3 Inference Worker

**Decision (resolves B3)**: build a custom **ONNX Runtime worker** exposing the project's own gRPC contract over a Unix domain socket (`unix:///run/voice/infer.sock`; supported natively by grpc-go and grpcio). Reasons: bit-level parity with the reference preprocessing of each published model (tokenizers, Whisper-style log-mel features) is a *verification requirement*, and Python/numpy reference code can be reused unchanged. A Triton adapter (KServe protocol) can be added behind the same Go interface in Phase 4 for GPU scale-out, with preprocessing moved into an ensemble.

- **Implementation**: Python 3.11+, `grpc.aio`, `onnxruntime`. ORT releases the GIL during `run`, so each model type runs as a separate process pool (`instances` per model, `intra_op_threads=1`, int8 where available). Latency-critical models (Turn, Backchannel) and best-effort models (large embedding, offline QA) never share a process.
- **Micro-batcher**: per-model async queue; flush on `max_batch` or `max_queue_delay` (default 3 ms, hard cap 5 ms). Each request carries `deadline_ms`; requests whose deadline would expire before execution are rejected immediately (`DEADLINE_EXCEEDED`) rather than computed.
- **Priority**: latency-critical queue is served strictly before best-effort.
- **Model registry** (`models.yaml`): `name`, `version`, `path`, `sha256`, `preprocess_id`, `batch {max, delay_ms}`, `timeout_ms`, `instances`, `languages`, `license_note`. Versions coexist. Hot reload: load new version, warm up with a canned batch, atomically switch routing, drain the old one.
- **Experiment routing**: each session carries `experiment_id` and per-model version pins; the kernel passes `model_version` per request, enabling A/B on live calls and dual-run on recordings.
- **Timeout budgets and degradation** (per call, enforced in the Go client with a circuit breaker):

| Call | Timeout | Fallback on timeout/open breaker |
| :-- | :-- | :-- |
| PredictTurn | 80 ms | Fixed silence window (baseline policy), event `InferenceDegraded` |
| ClassifyBackchannel | 30 ms | Acoustic-only rule decision (Section 4.5, L2) |
| Embed | 40 ms | Skip fast-path/speculation for this utterance |

- **Rate expectation**: remote calls are event-driven (pause trigger, re-evaluation, onset, partial change), on the order of hundreds per second at Tier A, not tens of thousands.

### 4.4 Turn-taking model strategy (resolves B5)

Published models differ in modality: **Pipecat Smart Turn v3** is audio-only (16 kHz mono, up to 8 s, Whisper-Tiny-based, BSD-2 licence); the open **LiveKit EOU** detector is transcript-text-based (it takes recent conversation context); LiveKit now also documents an audio-based detector, so confirm availability and licence terms at integration time. No off-the-shelf model takes agent text + ASR partial + audio jointly, so v2 does not pretend one does.

Turn prediction is therefore a set of **arms** selectable per session:

| Arm | Description |
| :-- | :-- |
| `fixed` | Fixed silence threshold (baseline, default 500 ms) |
| `audio` | Smart Turn on the raw ring (last up to 8 s of the current user turn) |
| `text` | EOU text model on (agent previous utterance, current ASR partial/final) |
| `fuse_rule` | `P = min(P_audio, P_text_cap)` style rules: text can veto early commit on clearly incomplete patterns (trailing conjunction, mid-digit sequence); audio provides the default |
| `fuse_weighted` | `P = w * P_audio + (1 - w) * P_text`, `w` tuned on the eval set |

Phase 1 ships `fixed` vs `audio` (+ `text` if ASR partials are stable enough); fusion arms are experiments evaluated against the same set. The worker returns per-modality probabilities (`audio_prob`, `text_prob`) so fusion logic stays in the kernel and can be iterated without redeploying models.

### 4.5 Three-Layer Arbitration Engine

All arbitration timing uses the injected **Clock** (Section 7.2) and the sample timeline.

#### Layer 1: Dynamic pause (EOU) with a precise window definition

Definitions (all times measured from `speech_end_ts` = acoustic end of last speech block):

- `t_trigger` (default **128 ms**, 4 VAD blocks): silence at which Turn evaluation is requested.
- `W(p)`: **total silence required before commit**, a function of the latest smoothed `P(EOU)`:

```text
p >= p_hi (0.8):          W = W_min  (default 200 ms)
p <= p_lo (0.3):          W = W_max  (default 1500 ms; 2500 ms in digit/address context)
p_lo < p < p_hi:          W = W_max - (p - p_lo) / (p_hi - p_lo) * (W_max - W_min)
```

- **Earliest commit** = `max(W(p), t_trigger + infer_ms)`. With `W_min = 200 ms`, a 30-50 ms Turn call finishes at about 160-180 ms, so the model result never delays a high-confidence commit.
- **Smoothing and hysteresis**: `p` is an EMA over evaluations; a commit requires the condition to hold on the latest evaluation, and `W` may only *shrink* after two consecutive evaluations above `p_hi` (prevents flicker).
- **Re-evaluation**: on every ASR partial change, and otherwise every 400 ms of continued silence. Re-evaluating on pure appended silence adds little, so it is rate-limited (at most about 2.5 calls/s per pausing session).
- **Hard cap**: if silence exceeds `W_max`, commit and let the dialogue layer handle it; a separate `no_speech_timeout` handles users who never speak.
- **ASR readiness**: at `t_trigger` the kernel calls `ASR.Finalize()` (vendor flush/finalize message) so a final transcript is usually ready by commit. Commit does not wait for vendor endpointing; if no final exists, a stable partial (unchanged for 2 consecutive partials or 150 ms) is used.
- Quantization: decisions are checked each 32 ms tick, adding up to 32 ms (about 16 ms mean) to S1 (accounted in Section 5).
- Thresholds `p_hi`, `p_lo`, `W_min`, `W_max` are **calibrated** on the pause evaluation set by a grid-search script in `eval/`, not hand-set.

#### Layer 2: Barge-in vs backchannel vs noise vs echo (resolves B4)

Problem with v1: a 150-250 ms window and a text-only classifier. Streaming ASR rarely emits a first partial that fast, and often drops "uh-huh" or coughs. v2 uses **three signals** and a **defined deadline policy**.

Flow while the state is `Speaking`:

1. **Onset gate**: VAD speech for >= 96 ms (3 blocks) and not `echo_suspect` leads to `InterruptPending`. Playback is optionally ducked (about -12 dB over 30 ms). ASR keeps running uninterrupted.
2. **Evaluate at +0, +100, +200, +300 ms and on every ASR partial**, combining:
   - **Acoustic features** (always available): speech duration so far, voiced fraction, energy contour, optional small non-speech-event classifier (cough/knock/click). Rule baseline first; learned model later.
   - **Lexical** (when text exists): `BackchannelClassifier` = per-language lexicon match first, then embedding nearest-neighbour / linear head over labeled exemplars (backchannel: acknowledgements; interruption: corrections, "wait", "hold on", questions, negations). Re-run each time text grows.
   - **Duration prior**: speech longer than `D_long` (default 700 ms) is treated as an interruption regardless of lexical class.
3. **Decision rule v1** (rule-based, replaceable by a learned combiner):
   - lexical = backchannel (conf >= `c_bc`) and duration < `D_long` -> **resume**
   - lexical = content/interruption (conf >= `c_int`) -> **interrupt**
   - no text and acoustic = non-speech event or very short burst -> **resume**
   - otherwise wait for more evidence until `D_verify`
4. **Deadline policy**: `D_verify` default **450 ms** from onset. On expiry: if user speech is still active, **interrupt** (`on_timeout: interrupt`); otherwise **resume**. Configurable per experiment.
5. **Resume**: unduck, clear pending, no ID changes, log `BackchannelFiltered` (with the text if any; backchannel text is *not* appended to the next user turn, but is available as an annotation flag).
6. **Interrupt**: execute the cancel procedure of Section 4.8 and open a new user turn that **includes the buffered onset audio and partials** (ASR never paused).
7. If the agent finishes (`TTSCompleted`) while pending, the pending speech becomes the start of a normal user turn.

#### Layer 3: Streaming intent, fast path and safe speculation

- Embedding model scores the stable partial against an in-memory vector index of intents/FAQs (with a lightweight head as an alternative). Similarity is *not* deterministic, so intents carry a **risk class**:

| Risk class | Examples | Fast-path conditions |
| :-- | :-- | :-- |
| `safe` | repeat, clarify, fixed FAQs | stable partial, similarity >= `s_safe` |
| `reversible` | offer transfer to human | stable partial, similarity >= `s_hi`, reply is a *confirmation prompt*, not the action |
| `irreversible` | hang up, do-not-call, cancel | ASR **final**, EOU **committed**, similarity >= `s_vhi` with margin over runner-up, and confirmation turn before acting |

- **Speculation** (LLM/RAG prefetch at `p >= p_prefetch`, default 0.6): allowed only for **side-effect-free work** (retrieval, draft generation without tool calls). No tool/API execution during speculation, ever.
- **Promotion rule**: on commit, a speculative generation is promoted only if its input text equals the final text (or normalized edit distance <= `eps`); otherwise it is cancelled and a committed generation starts.
- **Budget**: at most `max_speculations_per_node` concurrent speculative generations and 1 per session; wasted-generation ratio is a first-class metric.

### 4.6 State machine and identifiers (resolves B1)

**Two ID spaces** replace the single `epoch`:

| ID | Scope | Bumps when | Used on |
| :-- | :-- | :-- | :-- |
| `turn_id` | User side | A user turn is committed, or a confirmed barge-in starts a new user turn | ASR results, Turn predictions, intent results, backchannel classifications |
| `gen_id` | Agent side | Any new LLM/TTS generation starts (speculative or committed) | LLM tokens, TTS chunks, playout frames |

Rules:
- Cancelling a speculative generation invalidates **only that `gen_id`**. `turn_id` is untouched, so ASR results for the user's continuing speech are still accepted.
- Ingress validators: user-side results are accepted iff `turn_id == current_turn_id`; agent-side output is accepted iff `gen_id == live_gen_id` (or is the speculative generation currently in flight and not yet audible). Everything else is dropped and counted (`StaleDropped{kind}`).
- Every request to the worker/providers carries `(session_id, turn_id, gen_id)`.

**States**: `Idle`, `Listening`, `EvaluatingEOU`, `Thinking` (flag: speculative / committed), `Speaking`, `InterruptPending`, `Closing`.

**Transition table**

| State | Event | Next | Actions |
| :-- | :-- | :-- | :-- |
| Idle | SessionStarted (no greeting) | Listening | open `turn_id` |
| Idle | SessionStarted (greeting) | Speaking | allocate `gen_id`, start greeting |
| Listening | VADSpeechEnd + silence >= `t_trigger` | EvaluatingEOU | request Turn, `ASR.Finalize()` |
| EvaluatingEOU | speech resumes | Listening | cancel speculative `gen_id` if any; keep `turn_id` |
| EvaluatingEOU | `P >= p_prefetch` | EvaluatingEOU | start speculative `gen_id` (side-effect-free) |
| EvaluatingEOU | silence >= `W(p)` and text ready | Thinking (committed) | promote or cancel+start generation; `turn_id` closed |
| EvaluatingEOU | `no_speech_timeout` | Thinking (committed) | emit `UserSilenceTimeout`, dialogue policy decides |
| Thinking (committed) | user speech, no audio emitted yet | EvaluatingEOU / Listening | run L2 evidence rules; if not backchannel: cancel `gen_id`, **reopen the same user turn** ("late continuation") and merge text |
| Thinking | first TTS frame emitted | Speaking | start playout accounting |
| Speaking | echo-clean onset >= 96 ms | InterruptPending | duck, start verification |
| Speaking | `TTSCompleted` | Listening | open next `turn_id` |
| InterruptPending | resolved as backchannel/noise | Speaking | unduck, log |
| InterruptPending | resolved as interruption or deadline with active speech | Listening | cancel `gen_id`, flush, fade, truncate history, bump `turn_id` |
| InterruptPending | `TTSCompleted` | Listening | pending speech becomes the user turn |
| Any | hangup / fatal error | Closing | root context cancel, idempotent cleanup |

### 4.7 Providers (ASR / LLM / TTS) and determinism

- All providers are streaming with `ctx`, so upstream generation and network reads close within milliseconds of cancel.
- **ASR interface requires `Finalize(ctx)`** (force flush) in addition to audio push and partial/final results.
- **Connections**: reuse underlying HTTP/2 or gRPC connections; open streaming sessions on demand at call start; no idle WebSocket pools (vendors bill by open stream).
- **Mock and replay providers** (variance control):
  - `MockLLM`: fixed replies / recorded reply playback.
  - `ReplayASR`: replays a previously recorded run's partials/finals at their recorded sample offsets.
  - `ReplayTTS`: plays pre-rendered audio with recorded TTFB.
  - A run is therefore either `live` (real providers) or `replay` (all non-model components deterministic), and the manifest says which.

### 4.8 Playout, cancel and history truncation

- **Bounded send-ahead**: TTS audio is released to the pacer at most `send_ahead_ms` (default 100) ahead of the playout clock, so little unplayed audio is committed to the network.
- **Playout position feedback**: the web test client reports `PlayoutAck{pts}` about every 100 ms (WebSocket message or data channel). The truncation point = last acked position (fallback when no ack: `sent - client_buffer_estimate`, default 150 ms, reported as lower-confidence).
- **Cancel procedure** (target decision-to-silence at server < 20 ms):
  1. cancel LLM/TTS contexts (`gen_id` invalidated);
  2. drain pacer queue for the session;
  3. apply a 10 ms fade-out to the last emitted frame (prevents pops);
  4. send a `flush` command to controlled clients so they discard buffered playout (for unmodified clients the residual tail is bounded by send-ahead + jitter buffer and is **measured**, not assumed);
  5. map the truncation point to text via TTS word/char alignment timestamps (provider alignment where available, otherwise a duration-proportional estimate flagged `approx`);
  6. write only the heard portion to history; mark it `[interrupted]`.
- Metrics: `cancel_decision_ms` (onset to cancel issued), `cancel_to_silence_ms` (client loopback measurement), `truncation_error_words`.

---

## 5. Latency Budget and Capacity Model (resolves B6)

### 5.1 Canonical server timeline (exactly 5 stages)

| Stage | From | To |
| :-- | :-- | :-- |
| S1 Endpoint | `speech_end_ts` (acoustic truth) | EOU commit |
| S2 Text ready | commit | usable ASR text (0 if ready earlier; ASR runs during S1) |
| S3 Intent/route | text ready | route chosen (fast-path / speculative promote / LLM) |
| S4 Generation | route | first synthesizable chunk |
| S5 Synthesis + egress | chunk | first audio frame leaves the server |

A **client stage S6** (network + codec + jitter + playout, about 100-200 ms in browser WebRTC, more on PSTN) is measured by the web client and reported separately; it is not part of the server timeline.

### 5.2 Per-path budgets (P50 / P95 per stage, milliseconds)

| Path | S1 | S2 | S3 | S4 | S5 | Server total P50 | Sum of stage P95 |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| Fast-path (cached or pre-synthesized reply) | 230 / 330 | 10 / 60 | 10 / 25 | 5 / 15 | 10 / 30 | **265** | 460 |
| Speculative hit (streaming TTS) | 230 / 330 | 10 / 60 | 10 / 25 | 40 / 120 | 90 / 170 | **380** | 705 |
| Cold LLM (local small or cloud) | 230 / 330 | 10 / 60 | 10 / 25 | 300 / 700 | 90 / 170 | **640** | 1285 |

Notes:
- The "500 ms-level" claim holds for the first two paths only (perceived P50 about 415 and 530 ms with S6 of about 150 ms). The cold path is reported, not gated, because it depends on the LLM.
- Summed P95s are a conservative upper bound; **end-to-end P95 is measured directly**, never summed.
- S1 includes `W_min = 200 ms` plus tick quantization (about 16 ms mean). The Turn call (about 30-65 ms, hardware dependent) overlaps S1 and only matters when `P` is low.

### 5.3 Capacity model (estimates to be replaced by Phase 0 measurements)

- **VAD**: about 31 blocks/s/session in-process, under 1 ms per block per core class; batched per shard per tick.
- **Codec**: libopus decode + encode per session about 50 frames/s each; estimate 0.1-0.3 ms per frame pair, so 1000 sessions need on the order of 5-15 cores for codec alone (measure).
- **Turn calls**: rate about `sessions x pause-duty x re-eval rate` (<= 2.5/s per pausing session); CPU cost per call 12-65 ms depending on hardware (published figures range from about 12 ms to about 65 ms). Provision Turn instances as `P95_rps x measured_ms / 1000` cores; GPU or Triton adapter is the Phase 4 lever if CPU is insufficient.
- **Memory**: raw ring 0.5 MB/session + ASR/TTS buffers; budget about 1 MB/session.
- **Wire**: Turn requests carry at most one utterance (typically 50-150 KB); at 200 req/s that is about 10-30 MB/s over UDS, which is comfortable.

---

## 6. Interfaces and Contracts

### 6.1 Go kernel (illustrative)

```go
// Clock abstracts time: real for live runs, virtual for fast deterministic replay.
type Clock interface {
    NowSamples() int64                 // sample-clock position
    NewTimer(d time.Duration) Timer    // virtual or wall-clock
}

// Tags scope every async message (Section 4.6).
type Tags struct {
    Session uint32
    TurnID  uint64 // user side
    GenID   uint64 // agent side
}

type FrameHeader struct {
    Session    uint32
    Seq        uint64
    PtsSamples int64
    SampleRate int
}

type VADEngine interface { // in-process, tick-batched
    ProcessTick(batch []VADBlock) []VADResult // one 512-sample block per active session
}

type TurnPredictor interface {
    Predict(ctx context.Context, t Tags, req TurnRequest) (TurnResult, error)
}

type BackchannelClassifier interface {
    Classify(ctx context.Context, t Tags, req BCRequest) (BCResult, error)
}

type Embedder interface {
    Embed(ctx context.Context, t Tags, text string) ([]float32, error)
}

type StreamingASR interface {
    Push(pcm []byte, ptsSamples int64) error
    Finalize(ctx context.Context) error     // force flush
    Results() <-chan ASRResult              // partial / final, tagged with pts range
}
```

### 6.2 Inference worker gRPC (custom service over UDS)

```proto
syntax = "proto3";
package voice.infer.v1;

message Ctx {
  string session_id   = 1;
  uint64 turn_id      = 2;
  uint64 gen_id       = 3;
  uint32 deadline_ms  = 4;   // relative budget; worker rejects if it cannot be met
  string model        = 5;
  string model_version= 6;   // empty = default; set for A/B
  string experiment_id= 7;
}

message TurnRequest {
  Ctx ctx = 1;
  bytes  pcm16_16k    = 2;   // last <= 8 s of current user turn (raw branch)
  string agent_text   = 3;   // previous agent utterance (text arm)
  string user_text    = 4;   // current partial/final (text arm)
  string language     = 5;
}
message TurnResponse {
  float  eou_prob     = 1;   // model-native probability for the arm used
  float  audio_prob   = 2;   // set if audio arm ran
  float  text_prob    = 3;   // set if text arm ran
  string model_version= 4;
  uint32 infer_ms     = 5;
  uint32 queue_ms     = 6;
  uint32 batch_size   = 7;
}

message EmbedRequest  { Ctx ctx = 1; repeated string texts = 2; }
message EmbedResponse { repeated Vector vectors = 1; string model_version = 2; uint32 infer_ms = 3; }
message Vector        { repeated float v = 1; }

message BackchannelRequest {
  Ctx ctx = 1; string text = 2; uint32 speech_ms = 3;
  repeated float acoustic_features = 4; string language = 5;
}
message BackchannelResponse {
  bool is_backchannel = 1; float confidence = 2; string intent_label = 3;
  string model_version = 4; uint32 infer_ms = 5;
}

service Inference {
  rpc PredictTurn(TurnRequest)               returns (TurnResponse);
  rpc Embed(EmbedRequest)                    returns (EmbedResponse);
  rpc ClassifyBackchannel(BackchannelRequest) returns (BackchannelResponse);
  rpc ListModels(ListModelsRequest)          returns (ListModelsResponse);
  rpc Health(HealthRequest)                  returns (HealthResponse);
}
```

`DetectVAD` is intentionally absent from the default service (VAD is in-process). A remote VAD implementation may exist behind the `VADEngine` interface purely as an experiment arm.

### 6.3 Control-plane events

Low-frequency only; never per-frame audio.

`SessionStarted` (carries the **run manifest**: session id, config hash, model versions and hashes, clock mode, language, sample rate, provider modes), `VADSpeechStart`, `VADSpeechEnd`, `ASRPartial`, `ASRFinal`, `TurnEvaluated`, `SpeculationStarted`, `SpeculationCancelled`, `SpeculationPromoted`, `IntentMatched`, `InterruptPending`, `BackchannelFiltered`, `EchoSuspected`, `UserInterrupted`, `LLMFirstToken`, `TTSFirstAudio`, `TTSCancelled`, `TTSCompleted`, `PlayoutAck` (sampled), `StaleDropped`, `AudioDropped`, `VADLag`, `InferenceDegraded`, `UserSilenceTimeout`, `SessionEnded`.

Every event carries `ts_samples`, `turn_id`, `gen_id` and, where relevant, `latency_ms` and a small payload. Session metadata is recorded once in `SessionStarted`.

---

## 7. Verification Modes and Evaluation System

### 7.1 Two modes (unchanged in spirit, now with a shared clock model)

| Mode | Input | Verifies well | Verifies poorly |
| :-- | :-- | :-- | :-- |
| **Open-loop offline dual-run** | Annotated WAV sets fed to Plan A and Plan B | VAD segmentation, pause/EOU accuracy, per-event backchannel/interrupt classification, intent accuracy, WER/CER, replay stress | Multi-turn behavior after interruptions, real conversational flow |
| **Closed-loop real-time** | Browser (WebSocket/WebRTC), **simulated user**, optional SIP | Perceived latency, naturalness of pause handling, post-interrupt continuation and history reconciliation, real jitter and concurrency | Large-scale unattended WER statistics |

### 7.2 Clock modes and reproducibility

- **`realtime`**: wall-clock pacing; required for latency, jitter and concurrency results.
- **`virtual`**: the injected `Clock` advances as fast as processing allows; all silence/verification timers use it. Used for accuracy comparisons in `replay` mode. Because every timer goes through `Clock`, results are repeatable bit-for-bit given the same manifest.
- **Record then replay**: a `live` run records ASR partials/finals (with sample offsets), TTS audio + alignment, and LLM text. Subsequent `replay` runs consume these, so Plan A vs Plan B differ only in the arbitration/model under test.
- **Run manifest** (`run_manifest.json`): git SHA, config hash, model versions + SHA-256, dataset hash, clock mode, provider modes, seed, hardware. Runs whose quality flag is `degraded` (Section 4.1) are excluded from comparisons.

### 7.3 Metric definitions

Ground truth uses annotated spans per audio: `eot` (true end of turn), `pause` (within-turn pause, with duration), `backchannel`, `interrupt`, `noise`.

| Metric | Definition |
| :-- | :-- |
| **Premature Interruption Rate (PIR)** | Fraction of annotated within-turn `pause` spans at which the agent emitted first audio before the user resumed |
| **Response Gap** | `first_agent_audio_ts - true_eot_ts` for annotated `eot`; report P50/P95; also `excess_wait = max(0, commit_ts - true_eot_ts - W_min)` |
| **False Barge-in Rate (FBR)** | Fraction of annotated `backchannel`/`noise` events during agent speech that caused `TTSCancelled` |
| **Interruption Recall** | Fraction of annotated `interrupt` events that caused cancel within `T_int` (default 1 s) |
| **Cancel decision / cancel-to-silence** | Onset to cancel issued (server); cancel issued to client silence (loopback measurement) |
| **Backchannel F1** | Per-event classification over the labeled set (isolated, without audio-timing effects) |
| **Truncation error** | Absolute difference in words between recorded heard-text boundary and history boundary |
| **Intent P/R** | Per risk class; plus count of irreversible actions fired without confirmation (must be 0) |
| **Speculation** | Hit rate, cancel ratio, wasted-generation ratio, latency saved (P50) |
| **ASR WER/CER** | Standard, on the same sets |
| **System** | Concurrent streams, `frame_tick_lateness`, GC pause, inference queue wait, mean batch size, degrade rate, `StaleDropped` rate |

### 7.4 Datasets

1. **Pause set**: human recordings and TTS-synthesized utterances with controlled mid-utterance pauses (digit sequences, addresses, hesitations, long compound sentences) plus true end-of-turn cases. Initial target: >= 300 pause and >= 300 end-of-turn cases per language.
2. **Backchannel / noise / interruption set**: agent-playback scenarios with user acknowledgements, coughs, knocks, TV/background speech at an SNR sweep, plus genuine corrections/interruptions. Initial target: >= 300 events per class per language.
3. **Telephony variant**: the same sets round-tripped through 8 kHz G.711 (and optional packet-loss augmentation) to test upsampling and echo behavior.
4. **Reference scenarios**: Full-Duplex-Bench (pause handling, backchanneling, turn-taking, user interruption) is used as a source of scenario design and metric ideas; its primary target is full-duplex spoken-dialogue models, so scenarios are adapted to feed our kernel's user stream and score our event timeline.
5. **Annotation schema** in `eval/schema/` (JSON: `audio`, `lang`, `spans[{type,start_ms,end_ms,text?}]`) with an annotation guide (inter-annotator agreement reported for the pause and backchannel sets).

### 7.5 Simulated user ("sparring")

`eval/simuser` drives the closed loop with a **scenario DSL** (YAML):

```yaml
scenario: address-dictation-with-backchannel
language: en-US
steps:
  - say: {text: "My address is twelve", voice: v1}
  - pause: {ms: 900}
  - say: {text: "thirty four Oak Street"}
  - wait_agent_speech: {min_ms: 1500}
  - backchannel: {at_agent_offset_ms: 800, text: "uh-huh"}
  - noise: {type: cough, at_agent_offset_ms: 2200, snr_db: 10}
  - interrupt: {at_agent_offset_ms: 3000, text: "wait, that's wrong"}
expect:
  - no_agent_audio_during_pause: true
  - tts_cancel_within_ms: 450
  - tts_not_cancelled_for: [backchannel, noise]
```

Audio is rendered by a local TTS (fixed seeds) and fed in `realtime` mode with exact timing, so expectations are checked automatically against the event timeline. Randomized timing jitter and noise injection are seeded and recorded in the manifest.

---

## 8. Repository Structure

```text
voice-mvp/
├── cmd/
│   ├── server/                 # Go kernel entrypoint
│   └── replay/                 # offline replay / batch runner (virtual or realtime clock)
├── internal/
│   ├── clock/                  # Clock interface: real + virtual
│   ├── transport/              # websocket, pion webrtc, wav replay, (sip gateway adapter)
│   ├── audio/                  # re-framer, rings (sync.Pool), resampling, raw 16 s window, echo guard
│   ├── vad/                    # in-process Silero engine (sharded, tick-batched) + energy fallback
│   ├── pacer/                  # shared timer-wheel pacer, playout queue, send-ahead, flush/fade
│   ├── session/                # lifecycle, quotas, idempotent cleanup
│   ├── state/                  # state machine, turn_id / gen_id, ingress validators
│   ├── arbiter/                # L1 dynamic pause, L2 barge-in, L3 intent/speculation, fusion arms
│   ├── inference/              # worker gRPC client, circuit breaker, fallbacks, (triton adapter)
│   ├── provider/               # asr, llm, tts adapters + mock + replay providers
│   ├── experiment/             # session-level experiment config, model version pinning
│   └── telemetry/              # event timeline, metrics, run manifest
├── proto/                      # inference.proto (shared with worker)
├── inference-worker/           # Python ORT worker: batcher, registry, models.yaml, preprocess/
├── eval/
│   ├── schema/                 # annotation schema + guide
│   ├── datasets/               # manifests (data stored outside git, hashed)
│   ├── scorers/                # PIR, FBR, recall, response gap, truncation error, etc.
│   ├── calibrate/              # threshold grid search (p_hi, p_lo, W_min, W_max, c_bc ...)
│   └── simuser/                # scenario DSL runner + noise/TTS rendering
├── bench/                      # concurrency/jitter load tests, allocation benchmarks
├── web/                        # test client: mic/playout, PlayoutAck, flush, timeline panel
├── deploy/                     # docker compose, systemd, resource pinning examples
└── docs/                       # this design, ADRs, annotation guide, runbooks
```

---

## 9. Roadmap with Gates

Ordering principle: **test the riskiest hypothesis (do semantic turn detection and backchannel arbitration actually improve experience?) first on a thin vertical slice; scale afterwards.**

### Phase 0: Foundations and baselines
- Repo skeleton, CI, proto, `Clock` (real + virtual), event schema, run manifest, scorers, WAV replay runner.
- Fixed-silence baseline end-to-end on the pause set (PIR and Response Gap numbers exist before any model).
- Microbenchmarks: re-framer, ring, pacer allocations; Silero per-tick cost; Turn per-call cost; codec cost. These replace the Section 5.3 estimates.
- A small mock-provider concurrency run (Tier-A smoke) to de-risk the kernel early.

### Phase 1: Pause handling vertical slice (Gate G1)
- In-process Silero VAD; inference worker with Smart Turn (audio arm) and, if ASR partials suffice, the text arm; L1 dynamic window; `ASR.Finalize()` wiring.
- WebSocket transport + WAV replay; one streaming ASR, one TTS, `MockLLM`; 5-stage timeline.
- Calibrate thresholds; compare `fixed` vs `audio` (vs `text`, `fuse_*`). **Pass G1** or revise the approach before building more.

### Phase 2: Barge-in arbitration (Gate G2)
- L2 with acoustic + lexical signals, echo guard, deadline policy, `InterruptPending`, cancel/fade/flush, `PlayoutAck`, truncation reconciliation.
- Web client; simulated user; Pion WebRTC transport.
- Embedding/backchannel models in the worker. **Pass G2.**

### Phase 3: Intent fast path and speculation (Gate G3)
- Risk-classed intents, confirmation flow for irreversible actions, side-effect-free speculation, promotion rule, speculation budget. **Pass G3.**

### Phase 4: Scale and inference tuning (Gate G4)
- Tier A then Tier B load tests; micro-batch window and instance-group tuning; model hot-swap/A-B in live mode; optional Triton adapter/GPU; optional shared-memory transport only if profiling shows UDS copy cost matters. **Pass G4.**

### Phase 5 (optional)
- SIP gateway input (8 kHz path, echo guard mandatory), additional languages, learned combiner for L2.

---

## 10. Risks and Mitigations

| # | Risk | Mitigation |
| :-- | :-- | :-- |
| 1 | Inference queueing latency under load | Per-call deadlines and rejection, strict `max_queue_delay` (3-5 ms), priority queues, per-session fallback to fixed window / acoustic rules, Tier A/B gates |
| 2 | Over-denoising harming acoustic turn models | Raw branch is mandatory; NS only on the ASR branch; A/B arm covers NS on/off |
| 3 | Async mix-ups and post-interrupt audio leakage | Two ID spaces with ingress validators, `StaleDropped` metric, transition-table tests, fade/flush on cancel, property tests that replay shuffled message orderings |
| 4 | Offline results not matching perceived experience | Open-loop for accuracy only; closed-loop via browser and simulated user for feel; replay mode isolates arbitration from provider variance |
| 5 | Wrong turn/backchannel behavior from ASR variance | Acoustic signals in every decision, `Finalize()`, stable-partial rule, replay providers for comparisons |
| 6 | Model licence and availability changes (e.g. LiveKit model licence, new audio models) | `license_note` in the registry, check before integration, keep arms swappable, keep Smart Turn (BSD-2) as the default audio arm |
| 7 | TTS echo causing false barge-ins (esp. SIP) | Echo guard + loopback CI scenario; echo tagging metric `EchoSuspected` |
| 8 | Irreversible action triggered by a mis-heard partial | Risk classes, final+committed requirement, confirmation turn, metric "irreversible without confirmation == 0" |
| 9 | Truncation/history errors after barge-in | Playout acks, alignment timestamps, flagged `approx` fallbacks, `truncation_error_words` tracked |
| 10 | Scope creep back toward a production platform | Non-goals enforced; phase gates; scale work only after G1-G3 |
| 11 | Python worker throughput ceiling | Multi-process pools, ORT releases GIL, measured cost model (5.3), Triton adapter as an escape hatch behind the same Go interface |

---

## 11. Privacy, Compliance and Multilingual

- **Data classes**: raw audio, transcripts, timelines. Timelines never contain audio. `store_audio: none | clips | full` per run; default `none` outside annotated eval sets.
- **Egress honesty**: audio leaves the node only to the configured ASR/TTS vendor endpoint. For region-restricted data, use the vendor's in-region endpoint or a **local ASR provider** (offered as a provider option) so that no cross-region transfer occurs; document which providers are used in the manifest.
- **Consent and retention**: recording consent text for test participants; TTL-based lifecycle deletion; PII masking applied before transcripts are persisted; encryption at rest for any stored audio.
- **Multilingual**: VAD (Silero) is language-agnostic; Smart Turn v3 is multilingual (verify language coverage per target language); embeddings default to a **multilingual** model (candidates: multilingual-e5-small for speed, BGE-M3 if quality demands it; choose by benchmark, not by name); backchannel lexicons and exemplars are per language. English-only models are not allowed in multilingual runs.

---

## Appendix A: Traceability from review findings to v2

| Review item | Resolution | Section |
| :-- | :-- | :-- |
| B1 `epoch` conflates lifetimes | `turn_id` + `gen_id`, validators, full transition table | 4.6 |
| B2 Silero frame size / statefulness / remote hop | 32 ms blocks, in-process, tick-batched, state in Go | 4.2, 3.1 |
| B3 Triton contract mismatch, UDS uncertainty | Custom ORT worker over UDS gRPC; Triton as optional adapter | 4.3, 6.2 |
| B4 Backchannel depends on missing text | Acoustic + lexical + duration, deadline policy, echo guard | 4.5 L2, 4.1 |
| B5 Turn model modality mismatch | Arms: fixed / audio / text / fuse_rule / fuse_weighted | 4.4 |
| B6 Latency budget inconsistency | 5-stage timeline, per-path budgets, S6 separate, window definition | 5, 4.5 L1 |
| G1 No injectable clock | `Clock` interface, virtual mode | 7.2, 6.1 |
| G2 Cloud ASR nondeterminism | Replay providers, record then replay | 4.7, 7.2 |
| G3 Truncation accuracy | Send-ahead bound, fade, flush, playout acks, alignment | 4.8 |
| G4 Irreversible fast-path | Risk classes, confirmation, side-effect-free speculation | 4.5 L3 |
| G5 Outbound pacing | Shared timer-wheel pacer; real jitter metrics | 4.1 |
| G6 Zero-copy claims / frame dropping / per-frame RPC | In-process only; drop requests not audio; event-driven RPC | 3.2, 4.1, 4.3 |
| G7 CGO argument | Reframed rule: bounded sub-ms in-process only | 3.1 |
| G8 Transport ambiguity | WebSocket first, Pion WebRTC next, SIP optional | 3 diagram, 9 |
| G9 Multilingual mismatch | Multilingual models and per-language lexicons | 11 |
| G10 Privacy vs cloud ASR | Egress honesty, local ASR option, manifest records | 11 |
| E1 No thresholds | Acceptance criteria and phase gates | 2.3, 9 |
| E2 Undefined metrics | Metric definitions | 7.3 |
| E3 No datasets | Dataset plan and annotation schema | 7.4 |
| E4 No simulated user design | Scenario DSL and runner | 7.5 |
| S1 Scope conflict / risky assumption last | Verification-first positioning; vertical slice before scale | 1, 9 |

## Appendix B: Default parameters (all calibrated in Phase 0-1)

| Parameter | Default | Notes |
| :-- | :-- | :-- |
| `vad.block_ms` | 32 | 512 samples at 16 kHz |
| `vad.pos_threshold / neg_threshold` | 0.5 / 0.35 | tune on pause + noise sets |
| `t_trigger` | 128 ms | 4 blocks |
| `W_min / W_max` | 200 / 1500 ms | `W_max` 2500 ms in digit/address context |
| `p_hi / p_lo / p_prefetch` | 0.8 / 0.3 / 0.6 | calibrated per model/language |
| Turn re-evaluation | on partial change, else every 400 ms | rate-limited |
| `onset_gate_ms` (barge-in) | 96 | 3 blocks |
| `D_verify` | 450 ms | `on_timeout: interrupt`; no extension beyond this |
| `D_long` | 700 ms | speech longer than this is an interruption |
| `send_ahead_ms` | 100 | playout lookahead cap |
| `client_buffer_estimate` | 150 ms | fallback when no `PlayoutAck` |
| Fade-out on cancel | 10 ms | |
| Worker `max_queue_delay` | 3 ms (cap 5) | per model |
| Worker timeouts | Turn 80 / Backchannel 30 / Embed 40 ms | with circuit breaker |
| Raw ring | 16 s | about 0.5 MB/session |
| ASR send queue | 2 s | overflow marks run `degraded` |

## Appendix C: Items to confirm during Phase 0

1. Silero VAD export used exposes a batch dimension and matches reference outputs on a fixed test vector (parity test in CI).
2. Smart Turn and EOU preprocessing parity against the reference Python implementations (tolerance on probability, e.g. +/- 0.02).
3. Licence terms for every model in `models.yaml` (notably the LiveKit EOU model) are acceptable for the intended use.
4. Chosen streaming ASR vendor exposes a force-finalize/flush operation and word timestamps; chosen TTS exposes alignment timestamps (otherwise the `approx` truncation path is used).
5. Per-call CPU cost of Turn on target hardware (published figures vary widely), to size worker instances.
6. Browser echo behavior with the web test client (AEC convergence time, residual echo level) to set `echo.corr_threshold`.
