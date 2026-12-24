# voxflow 架构演进路线图（P0 / P1 / P2）

<p align="center">
  <a href="./phase3-roadmap.md">English</a> | <strong>简体中文</strong>
</p>

> **非商业声明**：本项目为**严格非商业性质的个人学习与研究项目**，仅用于理解全双工语音交互链路与前沿方向，不用于商业化部署。  
> **状态**：P0、P1、通用多语言引擎重构与生产级加固均已完成（G1 / G2 / G2-CS / G2-ML / G3 全部验证通过）  
> **范围**：零硬编码多语言全双工引擎、低延迟推测执行与词级时间戳截断、带同步副作用回滚审计的可打断工具调用、HTTP/1.1 二进制 UDS 推理与鉴权可观测性、电话网接入，以及指标触发式 P2 基础设施演进。

## 1. 基线与战略背景

voxflow 已完成全双工语音验证内核（Phases 0–5）的核心建设：

| 能力域 | 当前已验证状态 |
| :--- | :--- |
| **声学与语义 EOU（G1）** | 进程内 Silero VAD v5（CGO ONNX **有界会话池**）+ Smart Turn v3.2 int8 ONNX（23 语种）+ LiveKit Turn Detector `v0.4.1-intl`（14 语种），内置 **重校准置信度门控与动态融合**（`INFER_TEXT_EOU_SKIP_LOW=0.15`、`INFER_TEXT_EOU_SKIP_HIGH=1.0`、`INFER_TEXT_EOU_WEIGHT=0.45`、`INFER_TEXT_EOU_THRESH_SCALE=3.0`、`INFER_TEXT_EOU_ON_PARTIAL=0` 跳过未定稿 partial，含尾随数字旁路保护），走 **HTTP/1.1 长连接零 Base64 二进制 UDS**（`/v1/predict_turn_bin`，默认权限 `0660`，按 ORT 会话独立加锁与不可变 `PredictResult`）+ 语言无关 `SessionAdapter`。**G1 PASS**（留出集 `eot-bench-test-70`）：相对 `fixed-500ms` 基线 PIR `-70.6%`，Response Gap P50 `-36.0 ms`（`389 ms`），P95 `1481 ms`。 |
| **全双工打断（G2 / G2-CS / G2-ML）** | 两阶段 `Speaking -> InterruptPending (duck) -> Speaking (resume) / Listening (flush)`，配备 **SNR 自适应 `EchoGate`**、零硬编码 `UniversalBackchannelClassifier` + 带 **灰区前置过滤** 的可插拔 **`ONNXBackchannelClassifier`**（`BACKCHANNEL_MODEL_DIR`）、可选业务 `EscapeMatcher` 钩子、**Cartesia 词级时间戳截断**（`add_timestamps: true`），以及 Pion WebRTC（Opus 20 ms + RTCP/NACK 拦截器 + 串行化 ICE Restart + 12 秒瞬断宽限 + 浏览器原生 AEC3）与模块化 ES 前端（`web/{app,waveform,transport,arch-graph,inspector,i18n}.js`）。**G2、G2-CS 与 G2-ML（JA/KO/ES/FR/DE/AR/TH 及混说）全部 PASS**。 |
| **低延迟与 Agent 运行时（P0 + P1）** | 端到端流式 LLM → 分句器 → 流式 TTS（Cartesia `sonic-3.6` 与 Deepgram `aura`/`flux`，支持 WS 连接池与通话启动预热）、声明式按语种最低成本模型路由（`internal/provider/capabilities.go`）与 ASR/LLM/TTS 统一熔断降级、标点不敏感且零副作用的推测式 LLM 预取（`prefetch.go`，配置工具时自动跳过）、`VOXFLOW_FILLER_DIR` 预缓存 WAV 填充语（`filler.go`）、可打断工具调用（`tools.go` 含同步副作用回滚审计 + 确定性 **G3 工具取消门禁**）、连续 `VOXFLOW_RESPONSIVENESS` `[0.0, 1.0]` 响应度控制、统一声明式 **`internal/lang`** Unicode 脚本与 BCP-47 包、空闲自动挂起且有界追赶的哈希时间轮 Pacer、多进程 `inference-worker` + **鉴权保护的 Prometheus `/metrics`**（支持 `Authorization: Bearer` / `?token=`），以及 8 kHz G.711 / Twilio Media Streams 适配器（`internal/telephony/{twilio,signature}.go`）。 |

### 为什么需要 Roadmap v3？

2025–2026 年生产级语音系统（LiveKit Agents v1.5+、Pipecat v1.x、Cartesia Sonic-3、Deepgram Nova-3、Full-Duplex-Bench v1.5/v2）沉淀出三条核心经验：

1. **体感延迟优先于单点模型延迟**：当 EOU 等待（`s1_endpoint_ms`）通过声学+文本融合调优后，用户感知的剩余空白主要来自 LLM TTFT（`s4_llm_ttft_ms`）、TTS 首包缓冲（`s5_tts_ttfb_ms`）以及工具调用或慢响应引发的长尾毛刺。零副作用**推测式 LLM 预取**、**0 ms 预缓存 PCM 填充语**与 **TTS 缓冲调优**可在不破坏话轮稳定性的前提下直接压缩体感延迟。
2. **生产级 Agent 必须能行动、能扩展、能接电话**：从对话演示走向真实客服/运营场景，需要**可打断工具调用（Function Calling）**、**多进程推理与 Prometheus 监控**，以及 **8 kHz G.711 电话网接入**（Twilio Media Streams / SIP）。
3. **避免过早引入重型 ML/基础设施复杂度**：服务端降噪、GPU/Triton 动态批处理与重型分类模型都带有显著运维与延迟成本，应当由明确的量化生产指标触发后再引入。

## 2. 演进总览

```mermaid
flowchart LR
    subgraph P0["P0: 低延迟与双语质量（已完成）"]
        P0A["纯 LLM 推测预取\n（严格零副作用）"]
        P0B["预缓存 PCM 填充语\n（0 ms 首包长尾遮蔽）"]
        P0C["Cartesia 与分句器调优\n（max_buffer_delay_ms + CJK/EN）"]
        P0D["中英混说双工评测\n（G2-CS）"]
    end

    subgraph P1["P1: Agent 工具能力、扩展与电话网（已完成）"]
        P1A["可打断工具调用\n（OpenAI SSE + genCtx 取消）"]
        P1B["多进程 inference-worker\n+ Prometheus /metrics"]
        P1C["8 kHz G.711 重采样 +\nTwilio Media Streams 适配器"]
    end

    subgraph P2["P2 / Phase 6: 推理演进与指标触发项"]
        P2A["服务端 NS / BVC\n（PSTN / 嘈杂呼叫中心触发）"]
        P2B["GPU / Triton 动态批处理\n（50+ 并发通话触发）"]
        P2C["路线 A：紧凑双头多语言语义模型\n（Slice 6.1 短路门控已完成；6.2–6.4 规划中）"]
        P2D["端到端任务完成门禁\n（G3 核心已落地，待扩 LLM-Judge）"]
    end

    P0A --> P1A
    P0B --> P1A
    P0C --> P0D
    P1A --> P2D
    P1B --> P2B
    P1C --> P2A
    P0D --> P2C
```

## 3. P0：体感延迟与中英混说质量

P0 聚焦在 Go 内核与评测框架内获得最高投入产出比的延迟与双语稳定性收益。

### 3.1 纯 LLM 推测式预取（严格零副作用）

- **问题**：在 `EvaluatingEOU` 阶段，仲裁器在静音开始后需等待 `W(p)`（通常 `200–450 ms`）确认用户说完。若仅在 `TurnCommitted` 后才发起 LLM 请求，`s4_llm_ttft_ms`（`250–600 ms`）将与 `s1_endpoint_ms` 完全串行叠加。
- **设计（`internal/session/prefetch.go`）**：
  - **触发条件**：开启 `EnablePrefetch`（`VOXFLOW_ENABLE_PREFETCH=1`）、未配置工具集（`len(Tools) == 0`），且 `EvaluatingEOU` 阶段 `eou_prob >= PPrefetch`（默认 `0.60`）并有非空转写文本时，使用独立 `prefetchCtx` 启动异步推测 LLM 流。
  - **零副作用不变量**：仅在内存缓冲增量文本，**绝不**推入 TTS、**绝不**修改 `s.hist`、**绝不**向前端发送 `OnTextDelta`，且配置了工具调用时自动跳过推测预取。
  - **命中晋升**：`TurnCommitted` 时若最终文本与预取文本一致（支持标点/空白归一化），直接将推测流晋升为当前 `gen`，立即经 `internal/chunker` 刷入 TTS，并在结构化日志中记录 `speculative_hit=true` 与 `speculative_saved_ms`。
  - **干净取消**：一旦发生文本分歧、`LateContinuation`、打断或会话关闭，立即取消 `prefetchCtx` 并丢弃内存缓冲。
- **预期收益**：命中轮次（约 60–75%）可抵消 `150–350 ms` 的有效 LLM TTFT。

### 3.2 预缓存 PCM 填充语（0 ms TTFA 长尾遮蔽）

- **问题**：即使启用推测预取，复杂推理、工具调用或上游抖动仍可能使 `s4 + s5` 超过 `800 ms`，造成冷场并诱使用户重复提问。
- **设计（`internal/session/filler.go`）**：
  - 按语种在内存中缓存预合成的 `16 kHz` 单声道 PCM16 填充音频（经 `VOXFLOW_FILLER_DIR` 加载）。
  - 当 `TurnCommitted` 后超过 `FillerDelayMs`（`VOXFLOW_FILLER_DELAY_MS`，如 `800 ms`）仍未收到真实 TTS 首帧时，直接将缓存 PCM 帧注入播放队列，实现 **0 ms TTFA**。
  - **打断与上下文隔离**：填充语遵循与正常 TTS 相同的 `gen_id`、`PlayoutControl`（`duck`/`resume`/`flush`）与 `genCtx` 取消规则，且**不写入** `s.hist`。

### 3.3 Cartesia 与分句器低延迟调优

- **Cartesia Sonic-3.6（`internal/provider/cartesia`）**：支持 `CARTESIA_MAX_BUFFER_DELAY_MS`（`max_buffer_delay_ms`），调优至 `150–250 ms` 可有效压低首块 `s5_tts_ttfb_ms` 而不破坏流式连贯性。
- **流式分句器（`internal/chunker`）**：采用双脚本阈值（CJK `MinSentenceCJK=3` / `FirstClauseCJK=8`；英文 `MinSentence=8` / `FirstClause=18` / `FirstChunkMaxWords=8`），在混说场景下确保最早的自然子句切分，同时避免误切小数点（`3.5`）、缩写（`e.g.`）或英文单词内部。

### 3.4 中英混说双工评测套件（G2-CS）

- **实现（`eval/calibrate/g2_codeswitch_test.go`）**：在虚拟时钟下对比 `vad_only` 与 `two_stage`，覆盖纯中文与中英混说真实打断、嵌入式逃生词、混说附和词（如 `"嗯 ok"`、`"好的 got it"`）、非语音噪声及混说分句器零丢字校验，强制通过完整 G2 门禁。

## 4. P1：可打断工具调用、水平扩展与电话网接入

### 4.1 可打断工具调用状态机

- **设计（`internal/session/tools.go` & `internal/provider/openai`）**：
  - 工具执行绑定至 `s.genCtx`，每轮最多执行 `MaxToolRounds`（默认 `4` 轮）；支持 OpenAI SSE `delta.tool_calls` 流式拼接。
  - 用户中途打断时立即取消 `s.genCtx`，中止在途工具；若存在已派发但被取消的副作用工具，在状态回滚时同步写入审计记录至对话历史，防止重复执行或历史丢失。
  - 与 P0 预缓存填充语天然配合：当工具耗时超过 `FillerDelayMs` 时自动播放填充语掩盖等待。

```mermaid
stateDiagram-v2
    [*] --> Listening
    Listening --> EvaluatingEOU : SilenceTrigger
    EvaluatingEOU --> EvaluatingEOU : eou_prob >= PPrefetch\n(仅纯 LLM 推测预取，无工具/TTS/Hist)
    EvaluatingEOU --> Thinking : TurnCommitted\n(命中则晋升预取 / 否则新启生成)
    Thinking --> ToolExecuting : LLMChunk.ToolCalls\n(绑定 genCtx；填充语计时生效)
    ToolExecuting --> Thinking : 工具结果写回\n(进入下一轮 LLM <= MaxToolRounds)
    ToolExecuting --> Listening : 用户打断 / 取消\n(取消 genCtx -> 同步记录副作用回滚审计)
    Thinking --> Speaking : FirstTTSFrame
    Speaking --> InterruptPending : EchoCleanOnset
    InterruptPending --> Speaking : ResolvedResume (附和词 / 噪声)
    InterruptPending --> Listening : ResolvedInterrupt (Flush + 截断 Hist)
    Speaking --> Listening : TTSCompleted
```

### 4.2 多进程 `inference-worker` 与 Prometheus 可观测性

- **Python 多进程扩展（`inference-worker/server.py`）**：通过 `INFER_WORKERS` 启动多进程 Worker（TCP 走 `SO_REUSEPORT`，UDS 走父进程连接池），按 `cpu_cores / INFER_WORKERS` 自动分配 ONNX 线程预算，启用 HTTP/1.1 长连接与按 ORT 会话加锁，并默认以 `0660` 权限创建 UDS Socket（`INFER_SOCKET_MODE`）。
- **零依赖 Go Prometheus 导出（`internal/telemetry/prom.go`）**：纯标准库实现，接入 `live.Server` 与 `cmd/server`（当配置 `VOXFLOW_TOKEN` 时受 `Authorization: Bearer` / `?token=` 鉴权保护），导出 `voxflow_active_calls`、`voxflow_turns_committed_total`、`voxflow_speculative_hits_total`、`voxflow_barge_in_total`、`voxflow_tool_calls_total` 及 S1/S4/S5 延迟直方图。

### 4.3 服务端 8 kHz G.711 电话重采样与 Twilio Media Streams

- **纯 Go 编解码与重采样（`internal/audio/resample.go`）**：零外部依赖的 ITU-T G.711 μ-law/A-law 编解码表及 8 kHz ↔ 16 kHz 抗混叠多相 FIR 重采样器。
- **Twilio Media Streams 适配器与签名校验（`internal/telephony/{twilio,signature}.go`）**：实现 `connected`/`start`/`media`/`stop` 协议解析、打断时 `clear` 排空指令，以及 `ValidateTwilioSignature`（`X-Twilio-Signature` HMAC-SHA1 常量时间校验）。

## 5. P2：指标触发式延迟演进项

为保持内核精简并避免过早引入运维成本，以下能力在达到量化生产阈值前保持按需触发：

| 能力 | 当前延迟原因 | 量化触发阈值 | 规划方向 |
| :--- | :--- | :--- | :--- |
| **服务端降噪（NS / BVC）** | 浏览器 WebRTC 原生 AEC3 + `EchoGate` 在耳机/常规环境已达成 `0%` FBR；浏览器音频叠加服务端降噪易引入失真并消耗每帧 5–15 ms CPU。 | PSTN/Twilio 嘈杂环境通话占比 > 15%，或背景旁白导致线上 FBR > `10%`。 | 在 VAD/ASR 前挂载可插拔 `AudioPreprocessor`（Krisp / DeepFilterNet / RNNoise），仅对 `telephony` 或 `aec_enabled=false` 会话开启。 |
| **GPU / Triton 动态批处理** | 多进程 CPU INT8 ONNX 在 8–16 vCPU 节点上即可稳定支撑 30–50 并发通话且满足 `150–250 ms` 预算，无需 GPU 成本。 | 单节点持续并发 **>= 50 路**，或 `inference-worker` 排队等待 `P95 > 40 ms` / 降级率 `> 1%`。 | 在现有 `TurnPredictor` UDS/gRPC 接口后接入 NVIDIA Triton（`max_queue_delay_microseconds: 5000`）。 |
| **紧凑双头多语言语义模型（Phase 6 / 路线 A）** | **Slice 6.1 已落地**（`HybridEOUPredictor` 置信度短路门控 + `ONNXBackchannelClassifier` 灰区前置过滤）；当前 `Qwen2.5-0.5B`（378 MB）仍是 CPU 高并发瓶颈。 | 单进程 CPU 语义推理需压低至 `< 25 ms`、单 Worker RSS `<= 200 MB`，或同时启用文本 EOU 与高精度多语言 Backchannel 分类。 | 按 [路线 A 完整迭代方案](./phase6-compact-eou-backchannel-plan.zh-CN.md) 推进 **Slices 6.2–6.4**：基于 `ibm-granite/granite-embedding-97m-multilingual-r2`（或词表裁剪版 `jhu-clsp/mmBERT-small`）结合大模型 API 离线打标训练单一双头 INT8 ONNX 模型，通过 `UNIFIED_SEMANTIC_MODEL_DIR` 合并替代 `turn-detector-v0.4.1-intl` 与独立 Backchannel ONNX。 |
| **端到端任务完成门禁（G3）** | **确定性核心已落地**（`eval/calibrate/g3_tool_eval_test.go`：多轮工具完成、参数完整性、Prometheus 计数与中途打断清理）。 | 接入首个生产级 LLM-as-a-judge 模拟用户评测集。 | 扩展多轮模拟用户回放框架以评估开放式任务成功率。 |

## 6. 目标延迟预算（P0 + P1 组合）

| 管线阶段 | v3 前基线（P50） | Roadmap v3 目标（P50） | 关键抓手 |
| :--- | :--- | :--- | :--- |
| `s1_endpoint_ms`（EOU 等待） | `240–360 ms` | `200–300 ms` | Smart Turn v3.2 + LiveKit Turn Detector `v0.4.1-intl` + `SessionAdapter` |
| `s4_llm_ttft_ms`（有效首字） | `350–500 ms` | `100–250 ms`（预取命中） | P0 纯 LLM 推测预取（`eou_prob >= 0.60`） |
| `s4_first_sentence_ms` | `120–220 ms` | `80–150 ms` | P0 分句器子句 / CJK 调优 |
| `s5_tts_ttfb_ms` | `150–250 ms` | `100–160 ms` | P0 Cartesia `max_buffer_delay_ms` 调优 |
| **体感响应间隔** | **~860–1,330 ms** | **~480–860 ms**（`800 ms` 长尾由 0 ms 填充语遮蔽） | P0 组合优化 + 预缓存 PCM 填充语 |
| **打断止声延迟（Time-to-Stop）** | `136 ms` P50 / `200 ms` P95 | `<= 200 ms` P50 / `<= 300 ms` P95 | 覆盖 EN、ZH、中英混说及在途工具调用 |

## 7. 验证与质量门禁

| 门禁 | 覆盖范围 | 通过标准 | 自动化入口 |
| :--- | :--- | :--- | :--- |
| **G1** | 中英停顿 / EOU（`livekit/eot-bench-data`） | 相对 `fixed-500ms` PIR 降幅 `>= 50%`；Gap P50 增量 `<= +100 ms` | `voxflow-replay` + `voxflow-calibrate` |
| **G2** | 中英全双工打断 | Recall `>= 90%`，FBR `<= 10%`（相对降幅 `>= 60%`），Stop P50 `<= 200 ms` / P95 `<= 300 ms`，Resume `>= 85%` | `go test -race ./eval/calibrate/...` |
| **G2-CS** | **中英混说双工 + 分句器** | 混说打断/附和词/逃生词满足全部 G2 阈值 + 零丢字分句延迟校验 | `eval/calibrate/g2_codeswitch_test.go` |
| **G2-ML** | **多语种双工 + 分句器（8+ 语种）** | JA、KO、ES、FR、DE、AR、TH 及跨语种混说满足全部 G2 阈值 + 零丢字分句校验（含印地语 `।`） | `eval/calibrate/g2_multilingual_test.go` |
| **G3** | **确定性工具调用与打断取消** | 多轮工具完成、参数完整性、Prometheus 计数准确、打断后无脏工具上下文 | `eval/calibrate/g3_tool_eval_test.go` |
