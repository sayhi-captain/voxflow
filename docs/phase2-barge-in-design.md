# Full-Duplex Barge-in & Arbitration Design

<p align="center">
  <strong>English</strong> | <a href="./phase2-barge-in-design.zh-CN.md">简体中文</a>
</p>

## 1. Goals & Core Principles

Phase 2 establishes production-grade **full-duplex barge-in** for `voxflow`, forming an observable, recoverable, and offline-calibratable arbitration loop that balances **low missed interruptions** against **low false barge-ins** from echo, noise, or backchannels.

- **End-to-End Time-to-Stop Target**: From genuine user speech onset to full client audio stop, maintain **P50 ≤ 200 ms / P95 ≤ 300 ms**.
- **Two-Stage Recoverable Architecture**: Reuse the `internal/state/state.go` state machine via `Speaking → InterruptPending (audio ducking / soft pause) → Speaking (false-interrupt resume) or Listening (confirmed interrupt)`, avoiding the trade-off trap of a single VAD threshold or word-count gate.
- **Context Consistency**: On confirmed barge-in, truncate the assistant message committed to LLM `hist` by **actual played audio progress**, preventing context drift where the model believes it finished speaking.
- **Transport Decoupling**: Validate core barge-in arbitration and the G2 gate on WebSocket + `AudioWorklet` + virtual-clock replay first, then add Pion WebRTC as an independent vertical slice.

## 2. Industry Benchmark Alignment

| Dimension | LiveKit Agents (v1.5+) | Pipecat (v1.x) | Production Voice Standards (Hamming / Evalgent / Maven) | `voxflow` Phase 2 Implementation |
| :--- | :--- | :--- | :--- | :--- |
| **Triggering** | VAD + Adaptive Interruption model distinguishing echo/backchannel from real barge-in | `UserTurnStartStrategy` (VAD onset + word count); high-priority `InterruptionFrame` | Avoid single global boolean or word-count-only triggers (`min_words=3` adds ~1.2 s talk-over and drops single-word stop cues) | **VAD onset soft pause + optional escape hook + async `ClassifyBackchannel` arbitration** |
| **False-Interrupt Recovery** | `resume_false_interruption=True` + `false_interrupt_timeout=2.0s` | `EmptyUserTurnConfig` fallback for empty turns | Even model classifiers retain ~14% false pauses; recovery is mandatory | `InterruptPending --ResolvedResume--> Speaking`, keeping `genCtx` alive during arbitration |
| **Boundary Protection** | `aec_warmup_duration` + `backchannel_boundary=(0.5, 1.0)` | Turn-level interruption sensitivity | First 0.5 s and last 1.0 s of playback are most prone to misclassifying short corrections as backchannels | `Per-Turn` `interruptible` flag + start/end boundary cooldown windows |
| **Cancel & Stop** | Cancel in-flight LLM/TTS and flush client audio track | Cancel LLM/TTS/cancellable tools and drain output queue | Streaming TTS chunking + immediate queue flush to eliminate 200–300 ms tail audio | `id.CancelGen(gen)` + `genCancel()` + client **10–15 ms Fade-out + Flush** |
| **Context Truncation** | Aligned transcripts by spoken timestamps | `LLMAssistantAggregator` commits only played text with `interrupted=True` | LLM history must reflect what the user actually heard | `PlayoutAck` + server-sent sample accounting + **Cartesia word-level timestamps** |
| **Evaluation** | Dual-track stereo recording + FBR/Recall curves | Smart Turn v3 + overlap regression sets | `Full-Duplex-Bench` (v1.5/v2) for overlap / backchannel / interruption / side-talk | `eval/scorers` (`FBR`, `InterruptionRecall`, `Time-to-Stop`, `ResumeRate`) + deterministic duplex replay |

## 3. Architecture & State Machine

Core Phase 2 contracts across the codebase:

- `internal/state/state.go`: `InterruptPending` state and `EchoCleanOnset` / `ResolvedResume` / `ResolvedInterrupt` transitions.
- `internal/inference/client.go` & `inference-worker/server.py`: `POST /v1/classify_backchannel` (HTTP/1.1 UDS).
- `internal/experiment/config.go` (offline replay defaults): `Barge{OnsetGateMs: 96, DVerifyMs: 450, DLongMs: 700, TIntMs: 1000}` and `Playout{SendAheadMs: 100, ClientBufferEstimateMs: 150, FadeOutMs: 10}`; live server defaults in `internal/config/defaults.go` use `OnsetGateMs: 80`, `DVerifyMs: 250`, `DLongMs: 500`, `EchoEnergyFloorDB: -32.0`, `DuckGain: 0.02`, `DuckRampMs: 20`.
- `internal/telemetry/event.go`: `InterruptPending`, `BackchannelFiltered`, `EchoSuspected`, `UserInterrupted`, `TTSCancelled`, `PlayoutAck`.
- `eval/scorers/scorers.go`: `FBR` (`false_barge_in_rate`), `InterruptionRecall` (`interruption_recall`), `Time-to-Stop`, and `False-Interrupt Resume Rate`.

### 3.1 Full-Duplex Barge-in State Machine

```mermaid
stateDiagram-v2
    [*] --> Listening
    Listening --> EvaluatingEOU : SilenceTrigger
    EvaluatingEOU --> Thinking : CommitReady
    Thinking --> Listening : LateContinuation
    Thinking --> Speaking : FirstTTSFrame

    Speaking --> Listening : TTSCompleted
    Speaking --> InterruptPending : EchoCleanOnset ("VAD >= OnsetGateMs & EchoClean")

    state InterruptPending {
        [*] --> DuckingOrPaused : "Send duck/pause; keep ASR active & track overlap"
        DuckingOrPaused --> Arbitrating : "Escape hook / ASR update / DVerifyMs reached"
    }

    InterruptPending --> Speaking : ResolvedResume ("Backchannel / Noise / Empty -> Send resume")
    InterruptPending --> Listening : ResolvedInterrupt ("Real barge-in / Escape / >= DLongMs -> Cancel+Fade+Flush")
    InterruptPending --> Listening : TTSCompleted ("TTS ends naturally -> promote overlap to next turn")
```

### 3.2 Full-Duplex Data & Control Flow

```mermaid
flowchart LR
    subgraph Client["Browser / WebRTC Client (web/{app,waveform,transport,arch-graph,inspector,i18n}.js)"]
        Mic["Mic + Browser AEC3 + 16kHz FIR"]
        Player["WebRTC Remote Audio / AudioWorklet Player (Duck / Resume / Fade+Flush / PlayoutAck)"]
    end

    subgraph Kernel["voxflow-server (Go Kernel)"]
        EchoGate["SNR-Adaptive Echo Gate (AEC Warmup + Energy/Ref Check)"]
        VAD["Silero VAD v5 (In-Process CGO ONNX Session Pool)"]
        ASR["Streaming ASR (Active During Speaking & InterruptPending)"]
        BargeArb["Barge-in Arbiter (OnsetGate / Escape Hook / DVerify / DLong)"]
        Session["Session State Machine (Speaking <-> InterruptPending -> Listening)"]
        Pacer["Idle-Parked Hashed-Wheel Pacer (Bounded Catch-up)"]
        Trunc["Context Truncator (PlayoutAck + Word Spans -> Truncated Hist)"]
    end

    subgraph Worker["inference-worker (Python HTTP/1.1 UDS)"]
        BC["POST /v1/classify_backchannel (Universal Acoustic/Structural or Multilingual ONNX)"]
    end

    Mic --> EchoGate --> VAD
    Mic --> ASR
    Pacer -->|"Ref Audio Energy / Playout State"| EchoGate
    VAD -->|"VADSpeechStart/End"| BargeArb
    ASR -->|"Partial/Final (Speaking & InterruptPending)"| BargeArb
    BargeArb -->|"ClassifyBackchannel (<= 80ms budget)"| BC
    BC -->|"is_backchannel, confidence, intent_label"| BargeArb
    BargeArb -->|"EchoCleanOnset / ResolvedResume / ResolvedInterrupt"| Session
    Session -->|"duck / resume / flush + gen_id"| Player
    Player -->|"PlayoutAck (played_samples, gen_id)"| Trunc
    Session --> Pacer --> Player
    Session --> Trunc
```

## 4. Six Core Subsystems

### 4.1 Acoustic Frontend, Echo Gate & Boundary Cooldown

1. **Client-Side AEC & Capability Reporting**
   - Browser `getUserMedia` enables `echoCancellation: true`, `noiseSuppression: true`, and `autoGainControl: true` without stacking redundant front-end denoisers.
   - `client_meta` reports `aec`, `ns`, `agc`, sample rates, and transport resampler mode.
   - Configurable `aec_warmup_ms` (default `0 ms` on browser WebRTC; recommended `1500–3000 ms` on PSTN/SIP) prevents self-interruption before AEC converges.
2. **Server-Side SNR-Adaptive Echo Gate (`EchoGate`)**
   - Tracks recent outbound Agent PCM energy (aligned by `ClientBufferEstimateMs`) against uplink microphone energy and Silero VAD probability.
   - When uplink energy falls below the adaptive noise/echo floor or correlates strongly with reference playback without double-talk lift, emits `telemetry.EchoSuspected` and suppresses `EchoCleanOnset`.
3. **Turn Boundary Cooldown**
   - Within `boundary_start_ms` (default `500 ms`) of TTS onset and `boundary_end_ms` (default `800 ms`) of playback tail, tightens backchannel filtering so immediate corrections or short answers to closing questions are not dropped.
4. **Overlap ASR Buffering & Natural-Completion Promotion**
   - During `Speaking` and `InterruptPending` (when `barge_in_strategy != "disabled"`), incoming ASR partials/finals buffer in `barge.finals` / `barge.interim`.
   - On `ResolvedInterrupt`, **or** when `TTSCompleted` fires naturally while in `InterruptPending`, buffered overlap text is promoted via `promoteOverlapToNextTurnLocked` into the next `turn_id` so the user's opening words are never lost.

### 4.2 Two-Stage Barge-in Arbiter

Implemented in `internal/arbiter/barge.go`, cleanly decoupled from EOU (`arbiter.go`):

- **Stage 1: Fast Entry to `InterruptPending` (`< 100 ms`)**
  - Trigger: State is `Speaking`, current turn is `interruptible`, `EchoGate` passes, and Silero VAD continuous speech reaches `OnsetGateMs` (live default `80 ms`; offline replay baseline `96 ms`, 3 × 32 ms frames).
  - Action: Transition `Speaking --EchoCleanOnset--> InterruptPending`, emit `telemetry.InterruptPending`, keep `genCtx` alive, send `duck` (attenuate gain) to the client, and record acoustic-truth `bargeStartTs`.
- **Stage 2: Parallel Final Arbitration (`100–450 ms`)**
  1. **Optional Domain Escape Hook (`<= 150 ms`)**: Caller-supplied `BargeConfig.EscapeMatcher` or `INFER_ESCAPE_PHRASES` (the kernel contains **zero hardcoded language lexicons**); matching immediately triggers `ResolvedInterrupt`.
  2. **Sustained Speech Fallback (`DLongMs`)**: Continuous user speech reaching `DLongMs` (dynamically tuned by continuous `VOXFLOW_RESPONSIVENESS` and language-agnostic `SessionAdapter`) triggers `ResolvedInterrupt`.
  3. **Async `ClassifyBackchannel` (`<= 80 ms` budget)**: Dispatches over HTTP/1.1 UDS to `POST /v1/classify_backchannel`. Runs the zero-weight language-agnostic `UniversalBackchannelClassifier` by default, or hot-swaps to `ONNXBackchannelClassifier` when `BACKCHANNEL_MODEL_DIR` is configured—applying a **gray-zone pre-filter** before ONNX inference (short-circuiting escape phrases, `?`/`!` punctuation, and substantive multi-unit interruptions so only ambiguous short utterances hit the model). Under [Route A (Phase 6)](./phase6-compact-eou-backchannel-plan.md), this head converges with Text EOU into a single compact multilingual dual-head encoder.
  4. **False-Interruption Timeout Recovery**: If user speech ends during `InterruptPending` (e.g., cough or door slam) and no valid ASR or renewed VAD arrives within `false_interrupt_resume_ms`, automatically transitions via `ResolvedResume`.

### 4.3 Atomic Cancellation, Fade-out & Client Flush

On `ResolvedInterrupt` (`session.interruptLocked`):

1. **Server Source Stop**: Calls `s.id.CancelGen(gen)` and `s.genCancel()`, terminating in-flight LLM streams, in-flight tool executions (recording any already-dispatched side-effect tool audits synchronously on rollback), and Streaming TTS (Cartesia / Deepgram), closing `s.ttsIn` and draining `s.pcm`.
2. **Telemetry**: Emits `telemetry.UserInterrupted` (`barge_detect_ms`, `arbitration_ms`, `reason`) and `telemetry.TTSCancelled` (`reason: "user_barge_in"`).
3. **Next-Turn Handoff**: Advances `s.id.NextTurn()`, promotes `barge.finals`/`barge.interim` to `s.finals`/`s.interim`, and preserves `s.userSpeaking` / `s.pendingEnd` seamlessly into Phase 1 EOU.
4. **Playout Control Wire Protocol (`internal/live/transport.go` & `web/transport.js` / `web/player-worklet.js`)**:

```json
// Server -> Client: soft pause / volume ducking (default DuckGain = 0.02)
{"type": "playout_control", "action": "duck", "gen_id": 4, "gain": 0.02, "ramp_ms": 20}

// Server -> Client: false-interrupt resume
{"type": "playout_control", "action": "resume", "gen_id": 4, "ramp_ms": 20}

// Server -> Client: confirmed barge-in, fade out and flush queued audio
{"type": "playout_control", "action": "flush", "gen_id": 4, "fade_out_ms": 10}

// Client -> Server: periodic and on-flush played-sample progress report
{"type": "playout_ack", "gen_id": 4, "played_samples": 19200}
```

### 4.4 Spoken-Text Context Truncation

- **Baseline Alignment (All TTS Providers)**: Tracks `chunkSpans` in `genState`. On barge-in, computes `playedSamples = min(lastPlayoutAckSamples, sentSamples - clientBufferEstimateSamples)`, truncates `s.reply`, commits `"<spoken>... [interrupted]"` to `s.hist`, and notifies the client via `OnText("agent", truncatedText)`.
- **Word-Level Alignment (Cartesia Default)**: `internal/provider/cartesia` sends `add_timestamps: true` by default and forwards `word_timestamps` into `genState.wordSpans`; barge-in truncates at exact word boundaries and falls back smoothly to proportional sample estimation for providers without word timestamps.
- **Ultra-Short Playback Filter**: When `played_samples < 3200` (`< 200 ms`), skips committing a fragmented assistant turn to keep conversation history clean.

### 4.5 Transport Evolution: WebSocket → Pion WebRTC

- `internal/live/transport.go` defines the unified `CallTransport` seam shared by WebSocket (`ws_transport.go`) and **Pion WebRTC** (`internal/rtc/`).
- `internal/rtc/` uses Opus 20 ms frames over UDP/SRTP with default Pion RTCP/NACK interceptors (`webrtc.RegisterDefaultInterceptors`), per-peer serialized `/rtc/restart` ICE restart handling, and a **12-second transient disconnect grace timer** (`Disconnected`/`Failed` arm the grace window; `Connected` cancels it; `Closed` tears down immediately).
- Browser transport logic is cleanly encapsulated in `web/transport.js` alongside `web/waveform.js`, `web/app.js`, `web/arch-graph.js`, `web/inspector.js`, and `web/i18n.js`.

### 4.6 Evaluation, Duplex Replay & G2 Gate

1. **Deterministic Duplex Replay**: `internal/replay` injects `interrupt`, `backchannel`, and `noise` segments at specified offsets after `Speaking` under virtual clock, supporting deterministic grid search over `OnsetGateMs` / `DVerifyMs` / `DLongMs`.
2. **G2 Exit Criteria (`eval/scorers` & `eval/calibrate`)**:

| Metric | Definition | G2 Target | Verified Result (`two_stage`) |
| :--- | :--- | :--- | :--- |
| **Interruption Recall** | Share of genuine interruptions triggering `TTSCancelled` within `TIntMs (1000 ms)` | **≥ 90%** | **100.0%** |
| **False Barge-in Rate (FBR)** | Share of backchannels / noise triggering `TTSCancelled` during `Speaking` | **≤ 10%** (`≥ 60%` rel. reduction vs `vad_only`) | **0.0%** (`-100.0%`) |
| **Time-to-Stop P50 / P95** | `UserInterrupted / TTSCancelled` timestamp minus acoustic speech onset | **P50 ≤ 200 ms / P95 ≤ 300 ms** | **136.0 / 200.0 ms** |
| **False-Interrupt Resume Rate** | Share of `InterruptPending` false triggers recovering via `ResolvedResume` | **≥ 85%** | **100.0%** |
| **Context Truncation Accuracy** | Word-level match between committed `hist` text and actually spoken audio | **≥ 90%** (word timestamps ≥ 98%) | Verified in G2 & Cartesia word-span tests |

## 5. Vertical Slices & Delivery Status

| Slice | Scope | Key Files | Status |
| :--- | :--- | :--- | :--- |
| **Slice 2.1** | Core hard barge-in + fade-out flush + wire protocol (`vad_only` baseline) | `internal/session/barge.go`, `internal/live/live.go`, `web/player-worklet.js`, `web/app.js` | **Completed** |
| **Slice 2.2** | Two-stage soft pause + `ClassifyBackchannel` + false-interrupt resume | `internal/arbiter/barge.go`, `internal/inference/client.go`, `inference-worker/server.py`, `internal/session/barge.go`, `internal/config/config.go` | **Completed** |
| **Slice 2.3** | Spoken-text context truncation + duplex replay + G2 calibration | `internal/session/barge.go`, `eval/scorers/scorers.go`, `eval/calibrate/g2.go`, `cmd/replay/main.go`, `cmd/calibrate/main.go` | **Completed (G2 PASS)** |
| **Slice 2.4** | Transport abstraction + Pion WebRTC (Opus 20 ms + RTCP/NACK + ICE restart + AEC3) | `internal/rtc/`, `internal/live/transport.go`, `web/transport.js` | **Completed** |
