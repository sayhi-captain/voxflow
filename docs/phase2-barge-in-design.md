# Phase 2 方案设计：全双工打断（Barge-in）与仲裁闭环

## 1. 目标与核心原则

Phase 2 旨在为 `voxflow` 建立生产级的**全双工打断（Full-Duplex Barge-in）**能力，在**“不说话盖过用户（低漏打断）”**与**“不因回声、噪声或附和词误停（低误打断）”**之间建立可观测、可恢复、可离线校准的仲裁闭环。

- **端到端止声延迟目标**：从用户真实开口到客户端完全止声（Time-to-Stop），控制在 **P50 ≤ 200 ms / P95 ≤ 300 ms**。
- **两阶段可恢复架构**：复用 `internal/state/state.go` 预留状态机，采用 `Speaking → InterruptPending（音频 Ducking / 软暂停）→ Speaking（误打断恢复）或 Listening（确认打断）`，避免单一 VAD 阈值或纯词数阈值导致的二选一困境。
- **上下文一致性**：确认打断后按**实际已播报音频进度**截断写入 LLM `hist` 的 assistant 文本，防止模型产生“以为自己已说完”的上下文漂移。
- **传输层解耦**：先在现有 WebSocket + `AudioWorklet` + 虚拟时钟回放链路上跑通核心 Barge-in 仲裁与 G2 门禁，再以独立垂直切片接入 Pion WebRTC。

## 2. 业界最佳实践对标

| 维度 | LiveKit Agents (v1.5+) | Pipecat (v1.x) | 业界生产级语音规范 (Hamming / Evalgent / Maven) | `voxflow` Phase 2 落地策略 |
| :--- | :--- | :--- | :--- | :--- |
| **触发机制** | VAD + 自适应打断模型（Adaptive Interruption），区分回声/附和词与真实打断 | `UserTurnStartStrategy`（VAD 启动 + 词数策略）；高优先级 `InterruptionFrame` 抢占队列 | 禁止全局单一布尔开关或纯词数触发；纯 `min_words=3` 会带来 ~1.2s 说盖延迟并吞掉单字 `"停"` | **VAD Onset 触发软暂停 + 关键词逃生 + `ClassifyBackchannel` 异步仲裁** |
| **误打断恢复** | `resume_false_interruption=True` + `false_interruption_timeout=2.0s` | `EmptyUserTurnConfig` 兜底处理无转写打断 | 即使启用模型分类仍有约 14% 误停率，必须保留恢复路径 | `InterruptPending --ResolvedResume--> Speaking`，仲裁期内保持 `genCtx` 存活 |
| **边界保护** | `aec_warmup_duration` + `backchannel_boundary=(0.5, 1.0)` | 按业务环节动态调整打断敏感度 | 播报首 0.5s 与尾 1.0s 最易将纠正/短答误判为附和词 | 支持 `Per-Turn` 可打断策略（`interruptible`）及首尾边界冷却窗口 |
| **取消与止声** | 取消在途 LLM/TTS 并刷新客户端音频轨道 | 取消 LLM/TTS/可取消工具调用，清空传输层播放队列但保留背景音 | 流式 TTS 分块播放 + 即时排空未播队列，消除 200–300ms 尾音残留 | `id.CancelGen(gen)` + `genCancel()` + 客户端 **10ms Fade-out + Flush** |
| **上下文截断** | 基于对齐时间戳（Aligned Transcripts）截断未说出内容 | `LLMAssistantAggregator` 在 `transport.output()` 后仅提交已播出文本并标记 `interrupted=True` | 必须向 LLM 准确反映用户实际听到的位置 | `PlayoutAck` + 服务端已发样本数反推截断点（可选 Cartesia 词级时间戳） |
| **评测基准** | 立体声分轨录制 + 误打断/漏打断双曲线调参 | Smart Turn v3 + 独立重叠语音回归集 | `Full-Duplex-Bench` (v1.5/v2) 评估 overlap / backchannel / interruption / side-talk | 复用 `eval/scorers` 的 `FBR` 与 `InterruptionRecall`，补充 `Time-to-Stop` 与双工回放 |

## 3. 总体架构与状态机设计

`voxflow` 现有代码已预埋 Phase 2 的核心契约：

- `internal/state/state.go`：已定义 `InterruptPending` 状态及 `EchoCleanOnset` / `ResolvedResume` / `ResolvedInterrupt` 转移表。
- `proto/inference.proto`：已定义 `ClassifyBackchannel(BackchannelRequest) returns (BackchannelResponse)`。
- `internal/experiment/config.go`：已预留 `Barge{OnsetGateMs: 96, DVerifyMs: 450, DLongMs: 700, TIntMs: 1000}` 与 `Playout{SendAheadMs: 100, ClientBufferEstimateMs: 150, FadeOutMs: 10}`。
- `internal/telemetry/event.go`：已定义 `InterruptPending`、`BackchannelFiltered`、`EchoSuspected`、`UserInterrupted`、`TTSCancelled`、`PlayoutAck`。
- `eval/scorers/scorers.go`：已实现 `FBR`（`false_barge_in_rate`）与 `InterruptionRecall`（`interruption_recall`）。

### 3.1 全双工打断状态机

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
        [*] --> DuckingOrPaused : "发送 duck/pause; 保持接收 ASR 并计时"
        DuckingOrPaused --> Arbitrating : "关键词逃生 / ASR更新 / 达 DVerifyMs"
    }

    InterruptPending --> Speaking : ResolvedResume ("Backchannel / Noise / 无有效语音 -> 发送 resume")
    InterruptPending --> Listening : ResolvedInterrupt ("真实打断 / 关键词逃生 / 持续 >= DLongMs -> Cancel+Fade+Flush")
    InterruptPending --> Listening : TTSCompleted ("仲裁期间播报自然结束")
```

### 3.2 全双工数据流与控制流

```mermaid
flowchart LR
    subgraph Client["Browser / WebRTC Client"]
        Mic["Mic + Browser AEC3 + 16kHz FIR"]
        Player["AudioWorklet Player (Duck / Resume / 10ms Fade+Flush / PlayoutAck)"]
    end

    subgraph Kernel["voxflow-server (Go Kernel)"]
        EchoGate["Echo Gate (AEC Warmup + Energy/Ref Check)"]
        VAD["Silero VAD v5 (In-Process CGO)"]
        ASR["Streaming ASR (Speaking 期间保持开启)"]
        BargeArb["Barge-in Arbiter (OnsetGate / Keyword Escape / DVerify / DLong)"]
        Session["Session State Machine (Speaking <-> InterruptPending -> Listening)"]
        Pacer["Pacer + PumpFrame (10ms Fade-out / Track Played Samples)"]
        Trunc["Context Truncator (PlayoutAck -> Truncated Assistant Hist)"]
    end

    subgraph Worker["inference-worker (Python UDS)"]
        BC["POST /v1/classify_backchannel (Bilingual Rules + Acoustic / ONNX)"]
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

## 4. 六大核心子系统详细设计

### 4.1 声学前端与回声门控（Echo Gate & Boundary Cooldown）

1. **端侧 AEC 与能力上报**
   - 浏览器 `getUserMedia` 显式开启 `echoCancellation: true`、`noiseSuppression: true`、`autoGainControl: true`，避免前端重复叠加降噪模型。
   - 扩展 `client_meta` 上报 `aec_enabled` 与音频外设类型（耳机 / 扬声器）。
   - 支持配置 `aec_warmup_ms`（浏览器默认 `0 ms`，电话/SIP 链路建议 `1500–3000 ms`），防止通话初期 AEC 未收敛导致首句自打断。
2. **服务端回声门控（`EchoGate`）**
   - 在 `Speaking` 状态下，内核维护近期已下发 Agent PCM 能量（按 `ClientBufferEstimateMs` 延迟对齐）与上行 Mic 能量 / Silero VAD 概率。
   - 若上行能量低于 `echo_energy_floor_db` 或与参考播报能量高度相关且无双讲抬升，发射 `telemetry.EchoSuspected` 并阻断 `EchoCleanOnset`。
3. **话轮边界保护（Turn Boundary Cooldown）**
   - 在 Agent 刚开口的 `boundary_start_ms`（默认 `500 ms`）内与播报尾段 `boundary_end_ms`（默认 `800 ms`）内，收紧 Backchannel 过滤门槛（优先允许打断或直接开启新轮），避免把即时纠正或对结尾提问的简短回答误丢弃。
4. **解除 `Speaking` 阶段的 ASR 硬屏蔽**
   - 修改 `internal/session/session.go` 中的 `shouldIgnoreASRLocked`：当 `barge_in_strategy != "disabled"` 时，在 `Speaking` 和 `InterruptPending` 状态下保持接收 ASR Partial/Final，写入独立的 `bargeFinals` / `bargeInterim` 缓冲区。
   - 仅在 `ResolvedInterrupt` 确认后将其晋升为新 `turn_id` 的首段文本，彻底避免“打断瞬间前两个字丢失”。

### 4.2 两阶段打断仲裁器（Two-Stage Barge-in Arbiter）

在 `internal/arbiter/` 新增 `barge.go`，与 EOU 策略（`arbiter.go`）职责分离：EOU 负责静默结束判别，Barge-in 仲裁器负责重叠抢话判别。

- **Stage 1：快速进入 `InterruptPending`（目标 `< 100 ms`）**
  - 触发条件：处于 `Speaking` 且当前轮 `interruptible == true`，EchoGate 放行，Silero VAD 连续语音时长达到 `OnsetGateMs`（默认 `96 ms`，即 3 帧 32 ms 块）。
  - 执行动作：
    - 状态迁移 `Speaking --EchoCleanOnset--> InterruptPending`，发射 `telemetry.InterruptPending`。
    - 保留 `genCtx` 不销毁，向客户端下发 `duck`（降增益至 `-15 dB`）或 `pause` 控制指令，进入可恢复仲裁窗口。
    - 记录 `bargeStartTs = r.EventTs`（声学真相时间戳）。

- **Stage 2：多路并行终判（目标 `100–450 ms`）**
  1. **关键词即时逃生（`<= 150 ms`）**：ASR Partial/Final 命中强打断/纠正词表（中文：`等一下/等等/停/不对/不是/重新说/转人工`；英文：`wait/stop/hold on/no/actually/cancel`），立即触发 `ResolvedInterrupt`。
  2. **持续说话兜底（`DLongMs = 700 ms`）**：用户持续语音时长达到 `DLongMs`，或超过 `DVerifyMs`（`450 ms`）仍在持续说话，强制触发 `ResolvedInterrupt`。
  3. **`ClassifyBackchannel` 异步分类（`<= 80 ms` 预算）**：
     - 用户在 `DVerifyMs` 内出现短停顿或获得 ASR 文本时，通过 UDS 异步调用 `inference-worker` 的 `POST /v1/classify_backchannel`。
     - 请求体对齐 `proto/inference.proto` 的 `BackchannelRequest`：`text`、`speech_ms`、`acoustic_features`（RMS/ZCR/峰值能量等）、`language`。
     - 判为附和词（`is_backchannel == true` 且 `confidence >= bc_threshold`）：发射 `telemetry.BackchannelFiltered`，清空 `bargeFinals`/`bargeInterim`，执行 `ResolvedResume -> Speaking` 并下发 `resume`。
     - 判为真实打断：执行 `ResolvedInterrupt -> Listening`。
  4. **误打断超时恢复（False Interruption Recovery）**：
     - 若 `InterruptPending` 期间用户语音已结束（如咳嗽/关门声），等待 `false_interrupt_resume_ms`（默认 `600 ms`）仍无有效 ASR 转写且无新 VAD 触发，自动 `ResolvedResume` 恢复播报。

- **`inference-worker` 分类器演进**
  - **Phase 2a（双语基线）**：在 `inference-worker/server.py` 新增 `/v1/classify_backchannel`，实现零权重中英双语附和词/强打断词 + 短促时长声学特征分类器，CPU 耗时 `< 2 ms`。
  - **Phase 2b（模型化升级）**：引入轻量多语言 ONNX 分类模型（如 `mDeBERTa-v3-xs` / `MiniLM` 蒸馏微调，输入 `agent_text` + `user_text` + `speech_ms`），目标延迟 `< 25 ms`，通过 `INFER_BC_BACKEND` 配置热切换。

### 4.3 全链路取消、淡出与客户端 Flush

确认 `ResolvedInterrupt` 后执行原子取消（`session.interruptLocked`）：

1. **服务端止源**：调用 `s.id.CancelGen(gen)` 与 `s.genCancel()`，立即中止在途 LLM HTTP Stream 与 Cartesia Streaming TTS 连接，关闭 `s.ttsIn`，清空 `s.pcm`。
2. **遥测记录**：发射 `telemetry.UserInterrupted`（携带 `barge_detect_ms`、`arbitration_ms`、`reason`）与 `telemetry.TTSCancelled`（`reason: "user_barge_in"`，对齐 `eval/scorers/scorers.go`）。
3. **新轮交接**：调用 `s.id.NextTurn()`，将 `bargeFinals`/`bargeInterim` 移交为新轮 `s.finals`/`s.interim`，保留 `s.userSpeaking` 与 `s.pendingEnd`，无缝衔接 Phase 1 EOU 状态机。
4. **WebSocket 控制协议扩展（`internal/live/live.go` & `web/player-worklet.js`）**：

```json
// Server -> Client: 软暂停 / 音量衰减
{"type": "playout_control", "action": "duck", "gen_id": 4, "gain": 0.15, "ramp_ms": 20}

// Server -> Client: 误打断恢复播报
{"type": "playout_control", "action": "resume", "gen_id": 4, "ramp_ms": 20}

// Server -> Client: 确认打断，10ms 淡出并清空未播队列
{"type": "playout_control", "action": "flush", "gen_id": 4, "fade_out_ms": 10}

// Client -> Server: 定时（每 100ms）及 flush/播完时上报实际已播样本数
{"type": "playout_ack", "gen_id": 4, "played_samples": 19200}
```

5. **`web/player-worklet.js` 优化**：
   - 将 `prebuffer` 从 `100 ms` 调优至 `40–60 ms`，降低端侧缓冲延迟。
   - 收到 `flush` 时执行 `10 ms`（160 samples）本地线性/余弦增益斜坡衰减至 `0` 后再清空 `q`/`cur`，彻底消除爆音（Click/Pop）。
   - 所有控制指令校验 `gen_id`，防止网络乱序导致旧 `flush` 误杀新一轮播报。

### 4.4 上下文精确截断（Spoken-Text Context Truncation）

- **基础对齐（适配所有 TTS）**：在 `Session` 维护当前 `gen` 的 `chunkSpans []{text, startSample, endSample}`。打断发生时，取 `playedSamples = min(lastPlayoutAckSamples, sentSamples - clientBufferEstimateSamples)`，按样本落点截断 `s.reply`，在 `s.hist` 中写入 `"<已播文本>... [interrupted]"` 并通过 `OnText("agent", truncatedText)` 同步前端显示。
- **词级对齐增强（Cartesia）**：启用 Cartesia WebSocket `add_timestamps: true` 获取词级起止时间，实现词粒度截断，消除长句按比例估算误差。
- **极短播报过滤**：若 `played_samples < 3200`（`< 200 ms`，用户尚未听到有效词），跳过写入半字 assistant 消息，避免污染对话历史。

### 4.5 传输层演进：WebSocket → Pion WebRTC

- 抽象 `internal/transport.MediaTransport` 接口（`SendPCM`、`Control(duck/resume/flush)`、`OnPlayoutAck`、`OnAudio`），先由现有 `internal/live`（WebSocket）实现并完成 G2 校准。
- 在独立切片（Slice 2.4）中引入 **Pion WebRTC** 实现：使用 Opus 20 ms 帧与 UDP/SRTP 传输，消除 TCP 队头阻塞，并完整复用浏览器 WebRTC 原生 AEC3 管道。

### 4.6 评测体系、双工仿真回放与 G2 门禁

1. **双工离线回放（Simulated User Replay）**
   - 扩展 `internal/replay`：在虚拟时钟下，当 Session 进入 `Speaking` 后的指定偏移时刻（`offset_ms`）向音频输入流注入 `interrupt` / `backchannel` / `noise` 音频片段及模拟残留回声，支持对 `OnsetGateMs` / `DVerifyMs` / `DLongMs` 进行确定性网格搜索。
2. **评测数据集**
   - 对接 `Soul-AILab/SoulX-Duplug-Eval` 及参照 `Full-Duplex-Bench v1.5` 构造的四类重叠场景：真实打断（纠正/抢答）、中英文附和词、非语音噪声（咳嗽/敲击）、背景旁白。
3. **G2 准出指标（`eval/scorers` & `eval/calibrate`）**

| 指标 | 定义 | G2 门禁目标 | 当前实现状态 |
| :--- | :--- | :--- | :--- |
| **Interruption Recall** | 真实打断片段在 `TIntMs (1000ms)` 内触发 `TTSCancelled` 的比例 | **≥ 90%**（逃生词 ≥ 98%） | `eval/scorers/scorers.go` 已实现 |
| **False Barge-in Rate (FBR)** | Agent 播报期间 Backchannel / Noise 导致 `TTSCancelled` 的比例 | **≤ 10%**（较纯 VAD 基线下降 ≥ 60%） | `eval/scorers/scorers.go` 已实现 |
| **Time-to-Stop P50 / P95** | `UserInterrupted / TTSCancelled` 时间戳减去用户真实开口时间戳 | **P50 ≤ 200 ms / P95 ≤ 300 ms** | Phase 2 新增 |
| **False-Interrupt Resume Rate** | 进入 `InterruptPending` 的误触发成功 `ResolvedResume` 的比例 | **≥ 85%** | Phase 2 新增 |
| **Context Truncation Accuracy** | 被打断轮次写入 `hist` 的文本与实际播报文本的词级吻合度 | **≥ 90%**（词级时间戳模式 ≥ 98%） | Phase 2 新增 |

## 5. 分阶段实施路线（Vertical Slices）

| Slice | 核心范围 | 主要改动文件 | 阶段验收标准 | 当前状态 |
| :--- | :--- | :--- | :--- | :--- |
| **Slice 2.1** | 内核硬打断 + 淡出 Flush + 协议打通（纯 VAD 基线） | `internal/session/barge.go`, `internal/live/live.go`, `web/player-worklet.js`, `web/app.js` | 实时通话随时开口即停，无爆音、首字不丢；建立纯 VAD 打断基线 | **已完成** |
| **Slice 2.2** | 两阶段软暂停 + `ClassifyBackchannel` + 误打断恢复 | `internal/arbiter/barge.go`, `internal/inference/client.go`, `inference-worker/server.py`, `internal/session/barge.go`, `internal/config/config.go` | `"嗯嗯/好的"` 与咳嗽触发 Duck 后自动恢复；`"等一下"` 与持续抢话即时硬打断 | **已完成**（端到端实测通过） |
| **Slice 2.3** | 上下文精确截断 + 双工仿真回放 + G2 校准 | `internal/session/barge.go`, `eval/scorers/scorers.go`, `eval/calibrate/g2.go`, `cmd/replay/main.go`, `cmd/calibrate/main.go` | 离线双工集跑出 `VAD-only` vs `Two-Stage + Backchannel` 对比并满足 G2 门禁 | **已完成（G2 PASS：Recall 100%，FBR 0.0%，Stop P50 136 ms / P95 200 ms）** |
| **Slice 2.4** | 传输层抽象与 Pion WebRTC 接入 | `internal/rtc/`, `internal/live/transport.go`, `web/app.js` | 浏览器通过 WebRTC（Opus 20ms + 原生 AEC3）完成全双工通话与延迟回归 | **已完成**（端到端实测通过） |
