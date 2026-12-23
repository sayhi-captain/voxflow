# 全双工打断（Barge-in）与仲裁闭环设计

<p align="center">
  <a href="./phase2-barge-in-design.md">English</a> | <strong>简体中文</strong>
</p>

## 1. 目标与核心原则

Phase 2 旨在为 `voxflow` 建立生产级的**全双工打断（Full-Duplex Barge-in）**能力，在**“不说话盖过用户（低漏打断）”**与**“不因回声、噪声或附和词误停（低误打断）”**之间建立可观测、可恢复、可离线校准的仲裁闭环。

- **端到端止声延迟目标**：从用户真实开口到客户端完全止声（Time-to-Stop），控制在 **P50 ≤ 200 ms / P95 ≤ 300 ms**。
- **两阶段可恢复架构**：复用 `internal/state/state.go` 状态机，采用 `Speaking → InterruptPending（音频 Ducking / 软暂停）→ Speaking（误打断恢复）或 Listening（确认打断）`，避免单一 VAD 阈值或纯词数阈值导致的二选一困境。
- **上下文一致性**：确认打断后按**实际已播报音频进度**截断写入 LLM `hist` 的 assistant 文本，防止模型产生“以为自己已说完”的上下文漂移。
- **传输层解耦**：先在 WebSocket + `AudioWorklet` + 虚拟时钟回放链路上跑通核心 Barge-in 仲裁与 G2 门禁，再以独立垂直切片接入 Pion WebRTC。

## 2. 业界最佳实践对标

| 维度 | LiveKit Agents (v1.5+) | Pipecat (v1.x) | 业界生产级语音规范 (Hamming / Evalgent / Maven) | `voxflow` Phase 2 落地策略 |
| :--- | :--- | :--- | :--- | :--- |
| **触发机制** | VAD + 自适应打断模型（Adaptive Interruption），区分回声/附和词与真实打断 | `UserTurnStartStrategy`（VAD 启动 + 词数策略）；高优先级 `InterruptionFrame` 抢占队列 | 禁止全局单一布尔开关或纯词数触发；纯 `min_words=3` 会带来 ~1.2s 说盖延迟并吞掉单字 `"停"` | **VAD Onset 触发软暂停 + 可选逃生钩子 + `ClassifyBackchannel` 异步仲裁** |
| **误打断恢复** | `resume_false_interruption=True` + `false_interruption_timeout=2.0s` | `EmptyUserTurnConfig` 兜底处理无转写打断 | 即使启用模型分类仍有约 14% 误停率，必须保留恢复路径 | `InterruptPending --ResolvedResume--> Speaking`，仲裁期内保持 `genCtx` 存活 |
| **边界保护** | `aec_warmup_duration` + `backchannel_boundary=(0.5, 1.0)` | 按业务环节动态调整打断敏感度 | 播报首 0.5s 与尾 1.0s 最易将纠正/短答误判为附和词 | 支持 `Per-Turn` 可打断策略（`interruptible`）及首尾边界冷却窗口 |
| **取消与止声** | 取消在途 LLM/TTS 并刷新客户端音频轨道 | 取消 LLM/TTS/可取消工具调用，清空传输层播放队列但保留背景音 | 流式 TTS 分块播放 + 即时排空未播队列，消除 200–300ms 尾音残留 | `id.CancelGen(gen)` + `genCancel()` + 客户端 **10–15 ms Fade-out + Flush** |
| **上下文截断** | 基于对齐时间戳（Aligned Transcripts）截断未说出内容 | `LLMAssistantAggregator` 在 `transport.output()` 后仅提交已播出文本并标记 `interrupted=True` | 必须向 LLM 准确反映用户实际听到的位置 | `PlayoutAck` + 服务端已发样本数反推 + **Cartesia 词级时间戳精确截断** |
| **评测基准** | 立体声分轨录制 + 误打断/漏打断双曲线调参 | Smart Turn v3 + 独立重叠语音回归集 | `Full-Duplex-Bench` (v1.5/v2) 评估 overlap / backchannel / interruption / side-talk | `eval/scorers`（`FBR`、`InterruptionRecall`、`Time-to-Stop`、`ResumeRate`）+ 确定性双工回放 |

## 3. 总体架构与状态机设计

核心 Phase 2 契约分布在以下模块：

- `internal/state/state.go`：`InterruptPending` 状态及 `EchoCleanOnset` / `ResolvedResume` / `ResolvedInterrupt` 转移表。
- `internal/inference/client.go` 与 `inference-worker/server.py`：`POST /v1/classify_backchannel`（HTTP/1.1 UDS）。
- `internal/experiment/config.go`（离线回放基线默认值）：`Barge{OnsetGateMs: 96, DVerifyMs: 450, DLongMs: 700, TIntMs: 1000}` 与 `Playout{SendAheadMs: 100, ClientBufferEstimateMs: 150, FadeOutMs: 10}`；实时服务默认配置（`internal/config/defaults.go`）为 `OnsetGateMs: 80`、`DVerifyMs: 250`、`DLongMs: 500`、`EchoEnergyFloorDB: -32.0`、`DuckGain: 0.02`、`DuckRampMs: 20`。
- `internal/telemetry/event.go`：`InterruptPending`、`BackchannelFiltered`、`EchoSuspected`、`UserInterrupted`、`TTSCancelled`、`PlayoutAck`。
- `eval/scorers/scorers.go`：`FBR`（`false_barge_in_rate`）、`InterruptionRecall`（`interruption_recall`）、`Time-to-Stop` 与 `False-Interrupt Resume Rate`。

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
        [*] --> DuckingOrPaused : "发送 duck/pause; 保持接收 ASR 并缓存叠声"
        DuckingOrPaused --> Arbitrating : "逃生钩子 / ASR 更新 / 达 DVerifyMs"
    }

    InterruptPending --> Speaking : ResolvedResume ("Backchannel / Noise / 无有效语音 -> 发送 resume")
    InterruptPending --> Listening : ResolvedInterrupt ("真实打断 / 逃生钩子 / 持续 >= DLongMs -> Cancel+Fade+Flush")
    InterruptPending --> Listening : TTSCompleted ("仲裁期间播报自然结束 -> 自动晋升叠声文本至下一轮")
```

### 3.2 全双工数据流与控制流

```mermaid
flowchart LR
    subgraph Client["浏览器 / WebRTC 客户端 (web/{app,waveform,transport,arch-graph,inspector,i18n}.js)"]
        Mic["Mic + 浏览器 AEC3 + 16kHz FIR"]
        Player["WebRTC 远端音频 / AudioWorklet 播放器 (Duck / Resume / Fade+Flush / PlayoutAck)"]
    end

    subgraph Kernel["voxflow-server (Go 内核)"]
        EchoGate["SNR 自适应 Echo Gate (AEC Warmup + 能量/参考相关性)"]
        VAD["Silero VAD v5 (进程内 CGO ONNX 有界会话池)"]
        ASR["流式 ASR (Speaking 与 InterruptPending 期间保持开启)"]
        BargeArb["Barge-in 仲裁器 (OnsetGate / Escape Hook / DVerify / DLong)"]
        Session["会话状态机 (Speaking <-> InterruptPending -> Listening)"]
        Pacer["空闲挂起哈希时间轮 Pacer (有界追赶)"]
        Trunc["上下文截断器 (PlayoutAck + 词级时间戳 -> 截断 Hist)"]
    end

    subgraph Worker["inference-worker (Python HTTP/1.1 UDS)"]
        BC["POST /v1/classify_backchannel (语言无关声学/结构 或 多语言 ONNX)"]
    end

    Mic --> EchoGate --> VAD
    Mic --> ASR
    Pacer -->|"参考播报能量 / 播报状态"| EchoGate
    VAD -->|"VADSpeechStart/End"| BargeArb
    ASR -->|"Partial/Final (Speaking & InterruptPending)"| BargeArb
    BargeArb -->|"ClassifyBackchannel (<= 80ms 预算)"| BC
    BC -->|"is_backchannel, confidence, intent_label"| BargeArb
    BargeArb -->|"EchoCleanOnset / ResolvedResume / ResolvedInterrupt"| Session
    Session -->|"duck / resume / flush + gen_id"| Player
    Player -->|"PlayoutAck (played_samples, gen_id)"| Trunc
    Session --> Pacer --> Player
    Session --> Trunc
```

## 4. 六大核心子系统详细设计

### 4.1 声学前端、回声门控与边界保护

1. **端侧 AEC 与能力上报**
   - 浏览器 `getUserMedia` 显式开启 `echoCancellation: true`、`noiseSuppression: true`、`autoGainControl: true`，避免前端重复叠加降噪模型。
   - `client_meta` 上报 `aec`、`ns`、`agc`、采样率与传输重采样模式。
   - 支持配置 `aec_warmup_ms`（浏览器 WebRTC 默认 `0 ms`，电话/SIP 链路建议 `1500–3000 ms`），防止通话初期 AEC 未收敛导致首句自打断。
2. **服务端 SNR 自适应回声门控（`EchoGate`）**
   - 在 `Speaking` 状态下，内核维护近期已下发 Agent PCM 能量（按 `ClientBufferEstimateMs` 延迟对齐）与上行 Mic 能量 / Silero VAD 概率。
   - 若上行能量低于自适应噪声/回声底噪或与参考播报能量高度相关且无双讲抬升，发射 `telemetry.EchoSuspected` 并阻断 `EchoCleanOnset`。
3. **话轮边界保护（Turn Boundary Cooldown）**
   - 在 Agent 刚开口的 `boundary_start_ms`（默认 `500 ms`）内与播报尾段 `boundary_end_ms`（默认 `800 ms`）内，收紧 Backchannel 过滤门槛，避免把即时纠正或对结尾提问的简短回答误丢弃。
4. **叠声 ASR 缓存与自然播完晋升**
   - 当 `barge_in_strategy != "disabled"` 时，在 `Speaking` 和 `InterruptPending` 状态下保持接收 ASR Partial/Final，写入独立的 `barge.finals` / `barge.interim` 缓冲区。
   - 无论因 `ResolvedInterrupt` 确认打断，还是在 `InterruptPending` 期间 TTS 自然播完触发 `TTSCompleted`，都会通过 `promoteOverlapToNextTurnLocked` 将叠声文本无损晋升为新 `turn_id` 的首段文本，彻底避免“前两个字丢失”。

### 4.2 两阶段打断仲裁器（Two-Stage Barge-in Arbiter）

在 `internal/arbiter/barge.go` 中实现，与 EOU 策略（`arbiter.go`）职责完全分离：

- **Stage 1：快速进入 `InterruptPending`（目标 `< 100 ms`）**
  - 触发条件：处于 `Speaking` 且当前轮 `interruptible == true`，`EchoGate` 放行，Silero VAD 连续语音时长达到 `OnsetGateMs`（实时服务默认 `80 ms`；离线回放基线默认 `96 ms`，即 3 帧 32 ms 块）。
  - 执行动作：迁移至 `InterruptPending`，发射 `telemetry.InterruptPending`，保持 `genCtx` 存活，向客户端下发 `duck` 衰减增益指令，记录声学真值时间戳 `bargeStartTs`。
- **Stage 2：多路并行终判（目标 `100–450 ms`）**
  1. **可选业务逃生钩子（`<= 150 ms`）**：通过 `BargeConfig.EscapeMatcher` 或 `INFER_ESCAPE_PHRASES` 按业务注入强打断规则（内核本身**不硬编码任何语种词表**），命中即立即触发 `ResolvedInterrupt`。
  2. **持续说话兜底（`DLongMs`）**：用户持续语音时长达到 `DLongMs`（由连续 `VOXFLOW_RESPONSIVENESS` 与语言无关 `SessionAdapter` 动态调节），触发 `ResolvedInterrupt`。
  3. **`ClassifyBackchannel` 异步分类（`<= 80 ms` 预算）**：通过 HTTP/1.1 UDS 调用 `POST /v1/classify_backchannel`。默认运行零权重、完全语言无关的声学时长 + Unicode 结构分类器（`UniversalBackchannelClassifier`）；配置 `BACKCHANNEL_MODEL_DIR` 后自动热切换为多语言 ONNX 分类模型（`ONNXBackchannelClassifier`），并在推理前执行**灰区前置过滤**（直接短路逃生短语、`?`/`!` 疑问/感叹与明显多单元实质性打断，仅将灰区短句送入 ONNX）。后续将按 [路线 A（Phase 6）](./phase6-compact-eou-backchannel-plan.zh-CN.md) 与文本 EOU 合并至单一紧凑双头多语言编码器。
  4. **误打断超时恢复（False Interruption Recovery）**：若 `InterruptPending` 期间用户语音已结束（如咳嗽/关门声），等待 `false_interrupt_resume_ms` 仍无有效 ASR 转写且无新 VAD 触发，自动 `ResolvedResume` 恢复播报。

### 4.3 全链路取消、淡出与客户端 Flush

确认 `ResolvedInterrupt` 后执行原子取消（`session.interruptLocked`）：

1. **服务端止源**：调用 `s.id.CancelGen(gen)` 与 `s.genCancel()`，立即中止在途 LLM 流、在途工具调用（并将已派发副作用工具的取消审计记录同步写入对话历史）以及流式 TTS（Cartesia / Deepgram），关闭 `s.ttsIn` 并清空 `s.pcm`。
2. **遥测记录**：发射 `telemetry.UserInterrupted`（携带 `barge_detect_ms`、`arbitration_ms`、`reason`）与 `telemetry.TTSCancelled`（`reason: "user_barge_in"`）。
3. **新轮交接**：调用 `s.id.NextTurn()`，将 `barge.finals`/`barge.interim` 移交为新轮 `s.finals`/`s.interim`，保留 `s.userSpeaking` 与 `s.pendingEnd`，无缝衔接 Phase 1 EOU 状态机。
4. **播控协议（`internal/live/transport.go`、`web/transport.js` 与 `web/player-worklet.js`）**：

```json
// Server -> Client: 软暂停 / 音量衰减（默认 DuckGain = 0.02）
{"type": "playout_control", "action": "duck", "gen_id": 4, "gain": 0.02, "ramp_ms": 20}

// Server -> Client: 误打断恢复播报
{"type": "playout_control", "action": "resume", "gen_id": 4, "ramp_ms": 20}

// Server -> Client: 确认打断，淡出并清空未播队列
{"type": "playout_control", "action": "flush", "gen_id": 4, "fade_out_ms": 10}

// Client -> Server: 定时及 flush/播完时上报实际已播样本数
{"type": "playout_ack", "gen_id": 4, "played_samples": 19200}
```

### 4.4 上下文精确截断（Spoken-Text Context Truncation）

- **基础对齐（适配所有 TTS）**：在 `genState` 维护当前 `gen` 的 `chunkSpans`。打断发生时，取 `playedSamples = min(lastPlayoutAckSamples, sentSamples - clientBufferEstimateSamples)`，按样本落点截断 `s.reply`，在 `s.hist` 中写入 `"<已播文本>... [interrupted]"` 并通过 `OnText("agent", truncatedText)` 同步前端显示。
- **词级对齐（Cartesia 默认启用）**：`internal/provider/cartesia` 默认发送 `add_timestamps: true` 并解析 `word_timestamps` 透传至 `genState.wordSpans`；打断时优先按 `playedSamples` 与词级起止时间精确截断，其他未提供时间戳的 TTS 服务商平滑回退至采样比例估算。
- **极短播报过滤**：若 `played_samples < 3200`（`< 200 ms`，用户尚未听到有效词），跳过写入半字 assistant 消息，避免污染对话历史。

### 4.5 传输层演进：WebSocket → Pion WebRTC

- `internal/live/transport.go` 定义统一的 `CallTransport` 接口，由 WebSocket（`ws_transport.go`）与 **Pion WebRTC**（`internal/rtc/`）共同实现。
- `internal/rtc/` 采用 Opus 20 ms 帧与 UDP/SRTP 传输，注册 Pion 默认 RTCP/NACK 拦截器（`webrtc.RegisterDefaultInterceptors`），按 peer 串行化 `/rtc/restart` ICE Restart，并引入 **12 秒瞬断宽限窗口**（`Disconnected`/`Failed` 启动宽限计时器，`Connected` 自动取消，`Closed` 立即销毁）。
- 浏览器侧传输逻辑独立封装于 `web/transport.js`，与 `web/waveform.js`、`web/app.js`、`web/arch-graph.js`、`web/inspector.js` 及 `web/i18n.js` 解耦。

### 4.6 评测体系、双工仿真回放与 G2 门禁

1. **双工离线回放**：`internal/replay` 在虚拟时钟下于 `Speaking` 后指定偏移时刻注入 `interrupt` / `backchannel` / `noise` 片段，支持对 `OnsetGateMs` / `DVerifyMs` / `DLongMs` 进行确定性网格搜索。
2. **G2 准出指标（`eval/scorers` & `eval/calibrate`）**：

| 指标 | 定义 | G2 门禁目标 | 实测结果（`two_stage`） |
| :--- | :--- | :--- | :--- |
| **Interruption Recall** | 真实打断片段在 `TIntMs (1000ms)` 内触发 `TTSCancelled` 的比例 | **≥ 90%** | **100.0%** |
| **False Barge-in Rate (FBR)** | Agent 播报期间 Backchannel / Noise 导致 `TTSCancelled` 的比例 | **≤ 10%**（较 `vad_only` 降幅 ≥ 60%） | **0.0%**（`-100.0%`） |
| **Time-to-Stop P50 / P95** | `UserInterrupted / TTSCancelled` 时间戳减去用户真实开口时间戳 | **P50 ≤ 200 ms / P95 ≤ 300 ms** | **136.0 / 200.0 ms** |
| **False-Interrupt Resume Rate** | 进入 `InterruptPending` 的误触发成功 `ResolvedResume` 的比例 | **≥ 85%** | **100.0%** |
| **Context Truncation Accuracy** | 被打断轮次写入 `hist` 的文本与实际播报文本的词级吻合度 | **≥ 90%**（词级时间戳模式 ≥ 98%） | G2 与 Cartesia 词级时间戳测试已验证 |

## 5. 分阶段实施路线（Vertical Slices）

| Slice | 核心范围 | 主要改动文件 | 当前状态 |
| :--- | :--- | :--- | :--- |
| **Slice 2.1** | 内核硬打断 + 淡出 Flush + 协议打通（纯 VAD 基线） | `internal/session/barge.go`, `internal/live/live.go`, `web/player-worklet.js`, `web/app.js` | **已完成** |
| **Slice 2.2** | 两阶段软暂停 + `ClassifyBackchannel` + 误打断恢复 | `internal/arbiter/barge.go`, `internal/inference/client.go`, `inference-worker/server.py`, `internal/session/barge.go`, `internal/config/config.go` | **已完成** |
| **Slice 2.3** | 上下文精确截断 + 双工仿真回放 + G2 校准 | `internal/session/barge.go`, `eval/scorers/scorers.go`, `eval/calibrate/g2.go`, `cmd/replay/main.go`, `cmd/calibrate/main.go` | **已完成（G2 PASS）** |
| **Slice 2.4** | 传输层抽象与 Pion WebRTC（Opus 20ms + RTCP/NACK + ICE Restart + AEC3） | `internal/rtc/`, `internal/live/transport.go`, `web/transport.js` | **已完成** |
