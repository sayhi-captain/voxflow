# voxflow

<p align="center">
  <a href="./README.md">English</a> | <strong>简体中文</strong>
</p>

通话内能力验证服务：基于 Go 的全双工语音编排内核与离线评测框架，用于将 VAD（语音活动检测）、轮次判停（Turn Detection）和全双工打断（Barge-in）策略与锁定基线进行量化对比。项目实现对应 *Architecture Design v2: In-Call Capability Verification Service*（`in-call-verification-service-design-v2.md`）。

## 项目进度

| 阶段 | 范围 | 状态 |
| :-- | :-- | :-- |
| **Phase 0** | 基础内核、虚拟时钟确定性回放、合成停顿基线与 Tier-A 冒烟测试 | **已完成** |
| **Phase 0+** | 实时通话链路：WebSocket + 浏览器客户端（FIR 抗混叠重采样、AudioWorklet 播放器）+ Deepgram / OpenAI 兼容 LLM（厂商 thinking 方言与 400 自动回退）/ Cartesia + 词法动态判停 + `log/slog` 结构化遥测 + 分层配置 | **已完成**（端到端实测通过） |
| **Phase 1** | 停顿处理垂直闭环：进程内 Silero VAD v5（CGO + ONNX Runtime）、Python `inference-worker`（Smart Turn v3.2 int8 ONNX，UDS 通信）、`dynamic_prob` 判停（`W(p)`、`w_max_digit_ms`、可插拔 `TurnClassifier` 告别词快路径）、`eval/calibrate` 与中英全量 `livekit/eot-bench-data` G1 校准 | **已完成（G1 PASS：PIR -67.9%，Gap P50 -64.0 ms）** |
| **Phase 2** | 全双工打断仲裁（两阶段软暂停 `duck`/`resume`/`flush`、`EchoGate`、逃生词快路径、`/v1/classify_backchannel`）、上下文按播报进度截断、Pion WebRTC（Opus 20ms + 浏览器原生 AEC3 + 平滑音量渐变）、双工回放与 G2 校准（`voxflow-replay -barge-strategy` + `voxflow-calibrate -gate g2`） | **已完成（G2 PASS：Recall 100%，FBR 0.0%，Stop P50 136 ms / P95 200 ms）** |
| **Phase 3** | 低延迟 P0 闭环：安全推测执行（`EnablePrefetch` / `PPrefetch`，零副作用预取流无工具调用）、预缓存 PCM 填充语（`FillerManager` / `FillerDelayMs`）、Cartesia `max_buffer_delay_ms` 调优、中英混说双工打断（`g2_codeswitch_test.go`）与 G2-CS 校准 | **P0 已完成（G2-CS PASS）；P2 规划见 [`docs/roadmap-v3.md`](./docs/roadmap-v3.md)** |
| **Phase 4** | 多语言文本 EOU 动态融合（`text_prob`，LiveKit Turn Detector `v0.4.1-intl` + Smart Turn 按 ASR 置信度与语种支持度动态加权）、语言无关会话内在线自适应（`SessionAdapter`）、P1 可打断工具调用（Function Calling）、多进程 `inference-worker`（`INFER_WORKERS`）+ Prometheus `/metrics`、8 kHz G.711 电话重采样与 Twilio Media Streams 适配器 | **已完成** |
| **Phase 5** | 去硬编码与通用多语言全双工引擎重构：全面移除 Go/Python 双端硬编码中英词表，落地语言无关声学/结构打断分类器与可插拔多语言 ONNX 分类模型（`BACKCHANNEL_MODEL_DIR`）、SNR 自适应 `EchoGate`、连续 `VOXFLOW_RESPONSIVENESS` `[0.0, 1.0]` 控制、全 Unicode 脚本语言识别与通用流式分句、标点不敏感推测预取、Cartesia 词级时间戳精确截断（`add_timestamps`）、`VOXFLOW_FILLER_DIR` 实时加载与零 Base64 二进制 UDS 推理协议（`/v1/predict_turn_bin`） | **已完成** |

## 整体架构

```mermaid
flowchart LR
    subgraph Client["客户端 / 音频入口"]
        Mic["浏览器麦克风 (48kHz -> 16kHz FIR) / WAV 回放"]
        Spk["AudioWorklet 播放器 (16kHz PCM16)"]
    end

    subgraph Server["voxflow-server (Go 内核)"]
        Reframe["重分帧器 (32ms / 512 采样) + 16s 环形缓冲"]
        VAD["Silero VAD v5 (进程内 CGO ONNX) / Energy VAD"]
        ASR["流式 ASR 适配器 (Deepgram Nova-3)"]
        Clf["TurnClassifier (词法规则 / 可插拔模型扩展口)"]
        Arbiter["Arbiter: dynamic_prob W(p) 判停状态机"]
        Session["会话状态机与结构化日志 (slog)"]
        LLM["流式 LLM (OpenAI 兼容接口)"]
        Chunker["流式句子/子句切分器"]
        TTS["流式 TTS 适配器 (Cartesia Sonic-3)"]
    end

    subgraph Worker["inference-worker (Python Sidecar，二进制 UDS 通信)"]
        ST["Smart Turn v3.2 CPU int8 ONNX (audio_prob，23 语种)"]
        TextEOU["LiveKit Turn Detector v0.4.1-intl INT8 ONNX (text_prob，14 语种)"]
        BC["ClassifyBackchannel (语言无关声学/结构 或 多语言 ONNX 模型)"]
    end

    Mic --> Reframe
    Reframe --> VAD
    Reframe --> ASR
    VAD -->|"VADSpeechStart / VADSpeechEnd"| Session
    ASR -->|"Partial / Final + 置信度 + 语种"| Session
    Session -->|"PredictTurnBin (二进制 UDS，零 Base64)"| ST
    ST -->|"eou_prob (置信度与语种感知动态融合)"| Arbiter
    TextEOU -->|"语义未完否决 / 动态加权融合"| ST
    Session --> Clf
    Clf -->|"通用数字序列 / 可选业务扩展口"| Arbiter
    Arbiter -->|"TurnCommitted"| Session
    Session --> LLM --> Chunker --> TTS --> Spk
```

## 技术与模型选型

| 层级 | 当前选型 | 备选方案 | 选型理由与扩展性 |
| :-- | :-- | :-- | :-- |
| **VAD（语音活动检测）** | **Silero VAD v5**，通过 Go CGO + 官方 `libonnxruntime` 进程内直调（`-tags silero_onnx`，`internal/vad/silero_onnx.go`） | 纯 Go 能量阈值 VAD（保留为默认兜底）；Python worker RPC 方案 | 每 `32 ms` 帧亚毫秒级执行，无 UDS 跨进程开销；`go.mod` 保持纯标准库零三方依赖；关闭 `VOXFLOW_ENABLE_SILERO_ONNX=0` 仍可零 CGO 构建 Alpine 镜像。 |
| **声学轮次判停（EOU）** | **Smart Turn v3.2 CPU int8 ONNX**（`8.3 MB`，Whisper Tiny 编码器，`inference-worker/server.py` 内置纯 NumPy `80x800` Slaney log-Mel 特征提取） | PyTorch/Transformers 运行时；纯启发式兜底 | 镜像无需安装 `torch`/`transformers`；CPU 实测推理延迟 **P50=57 ms / P95=79 ms / P99=107 ms**，远低于 150 ms 预算；原生支持 23 种语言。 |
| **端点判停策略** | **`dynamic_prob`**（`internal/arbiter`）：将 `eou_prob` 在 `[p_lo, p_hi]` 线性映射到 `[w_min, w_max]`，叠加 `w_max_digit_ms`（2500 ms）与 `TerminalSamples` 上限（450 ms） | 固定静音（`fixed-500ms`）；纯词法规则（`dynamic_lexical`） | 打分模型与决策状态机解耦，基于采样时钟确定性执行；推理超时或异常时自动降级兜底。 |
| **文本 / 语义 EOU（`text_prob`）** | **LiveKit Turn Detector (`v0.4.1-intl`)** INT8 ONNX（`378 MB`，Qwen2.5-0.5B，支持中英等 14 语种，纯 `onnxruntime` + `tokenizers`），与 Smart Turn 并行推理并带语义未完否决保护；叠加 `LexicalClassifier` 告别词/数字快路径 | 轻量纯英文版 `livekit/turn-detector` (`v1.2.2-en`，`62.7 MB`)；纯声学模式（置空 `TEXT_EOU_MODEL_DIR`） | 结合 `agent_text + user_text` 判断语法与对话完整度，避免思考停顿被误截断；本机无 GPU 并行总耗时 **133–229 ms**，无需 PyTorch。 |
| **会话内自适应** | **`SessionAdapter`**（`internal/arbiter/adaptive.go`）：单通会话内自动追踪句内停顿与 `LateContinuation` 动态伸缩 `WMaxMs`，并根据附和词打断习惯自动收紧/恢复 `DLongMs` 与 `BCThreshold` | 全局固定 `.env` 阈值 | 零额外模型与算力开销，无需针对单个说话人反复调参，挂断即重置不跨用户污染。 |
| **停顿评测集（Phase 1）** | **`livekit/eot-bench-data`**（中英全量 2,088 条对话、2,516 个停顿片段，通过 `scripts/fetch_eot_bench.py` 导入） | 合成音频停顿集（`cmd/synthpause`，仅用于链路回归测试） | 真实人类中英文停顿与句末标注，manifest 内容哈希可复现（`972a2eaab454`）。 |
| **打断评测集（Phase 2）** | 规划候选：**`Soul-AILab/SoulX-Duplug-Eval`** | 自录打断数据集 | 用于 Phase 2 全双工打断与附和词（Backchannel）评测。 |
| **ASR / LLM / TTS** | Deepgram `nova-3` / OpenAI 兼容流式 LLM / Cartesia `sonic-3` | 任意实现 `internal/provider` 接口的服务商 | 全流式接入，LLM 适配器支持多厂商 thinking 方言控制与 HTTP 400 自动回退。 |

## Phase 1 G1 门禁校准结果

基于中英全量 **`livekit/eot-bench-data`**（`2,088` 条音频，`2,516` 个停顿区间，虚拟时钟，`quality=ok`）。
G1 门禁要求：相对锁定基线 `fixed-500ms`，PIR 相对降幅 **`>= 50.0%`**，且中位响应间隔（Response Gap P50）增量 **`<= +100.0 ms`**。

| 实验组 | 配置 / 阈值 | PIR (audio) | PIR 相对降幅 | Response Gap P50 | Gap 变化 | G1 判定 |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| `fixed-500ms`（锁定基线） | `fixed_silence_ms=500` | `0.457` | — | `425.0 ms` | — | 基线 |
| `dynamic_lexical` | `750 / 1200 / 450 ms` | `0.449` | `-1.8%` | `425.0 ms` | `0.0 ms` | FAIL |
| `dynamic_prob`（默认参数） | `p_hi=0.80, p_lo=0.30, w_min=200ms` | `0.236` | `-48.3%` | `233.0 ms` | `-192.0 ms` | FAIL |
| **`dynamic_prob_conservative`** | **`p_hi=0.92, p_lo=0.60, w_min=300ms`** | **`0.147`** | **`-67.9%`** | **`361.0 ms`** | **`-64.0 ms`** | **PASS** |

- 全量 4,977 次 Smart Turn v3.2 CPU 推理延迟：**P50 = 57 ms**，**P95 = 79 ms**，**P99 = 107 ms**，降级率仅 **0.24%**（12 / 4,989）。
- 仓库 `eval/configs/` 已内置两套校准预设：
  - `eval/configs/dynamic_prob_conservative.json`（`p_hi=0.92, p_lo=0.60, w_min=300ms`）：保守防抢话（G1 PASS）。
  - `eval/configs/dynamic_prob_balanced.json`（`p_hi=0.92, p_lo=0.60, w_min=200ms`）：低延迟均衡，同样可通过 G1。

## Phase 2 G2 门禁校准结果

基于虚拟时钟中英双工打断基准套件（`eval/calibrate/g2_test.go`，覆盖中英文逃生词、真实打断纠正、中英文附和词及非语音噪声共 14 类场景），并支持通过 `voxflow-replay -barge-strategy` 与 `voxflow-calibrate -gate g2` 复现。
G2 门禁要求：`Interruption Recall >= 90%`、`FBR <= 10%`（且相对 `vad_only` 降幅 `>= 60%`）、`Time-to-Stop P50 <= 200 ms / P95 <= 300 ms`、`False-Interrupt Resume Rate >= 85%`。

| 实验组 | Interruption Recall | False Barge-in (FBR) | FBR 相对降幅 | Time-to-Stop P50 / P95 | 误打断恢复率 | G2 判定 |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| `vad_only`（基线） | `100.0%` | `100.0%` | — | `72.0 / 72.0 ms` | — | 基线 |
| **`two_stage`（两阶段 + Backchannel）** | **`100.0%`** | **`0.0%`** | **`-100.0%`** | **`136.0 / 200.0 ms`** | **`100.0%`** | **PASS** |

## 当前已实现模块

- `internal/clock`：真实时钟与**虚拟时钟**（按到期时间严格排序，保证回放逐比特可复现）。
- `internal/audio`：512 采样 / 20 ms **重分帧器**、16 秒**原始音频环形缓冲**、8 kHz ↔ 16 kHz **G.711 μ-law/A-law 与多相 FIR 重采样器**（`internal/audio/resample.go`）、缓冲池与 WAV 读写（零分配守卫）。
- `internal/vad`：按 tick 批处理的 `Engine`、带**声学真值时间戳**的迟滞状态机、`energy`（RMS + ZCR 嘶声抑制）以及进程内 **Silero VAD v5** ONNX 运行器（`internal/vad/silero_onnx.go`，构建标签 `silero_onnx`）。
- `internal/state`：完整的 4.6 状态迁移表与 **`turn_id` / `gen_id`** 双代际校验。
- `internal/arbiter`：`Endpoint`（`TextAware`、`ProbAware`、`AdaptiveEndpoint`）、可插拔 `TurnClassifier` 策略工厂（`fixed`、`dynamic_lexical`、`dynamic_prob`）、两阶段全双工打断仲裁器 `BargeArbiter`（`EchoGate`、逃生词、`DVerify`/`DLong`、误打断恢复），以及单通会话在线自适应控制器 `SessionAdapter`（`internal/arbiter/adaptive.go`）。
- `internal/inference` 与 `inference-worker/`：启动时根据 Worker `/healthz` 预热耗时自动标定单次超时预算（兜底 `500 ms`，可通过 `VOXFLOW_INFER_TIMEOUT_MS` 覆盖）的 UDS/TCP 推理客户端，以及支持**多进程扩缩容（`INFER_WORKERS`）**、容器 CPU 配额自动分配线程、`heuristic`、`smart_turn_onnx`、`HybridEOUPredictor`（`Smart Turn v3.2` + `LiveKit Turn Detector v0.4.1-intl` 并行融合，且支持同停顿缓存 `audio_prob` 纯文本增量重评）和 `/v1/classify_backchannel` 的 Python Sidecar。
- `internal/chunker`：可配置的流式句子/子句切分器，用于压低 TTS 首包延迟。
- `internal/config`：分层配置加载（编译默认值 -> 可选 JSON 文件 -> 环境变量覆盖 -> 启动即校验），`Secret` 字段通过 `slog.LogValuer` 自动脱敏。
- `internal/session`：单通会话编排，输出标准五阶段时延指标（`s1_endpoint_ms`、`s3_route_ms`、`s4_llm_ttft_ms`、`s4_first_sentence_ms`、`s5_tts_ttfb_ms`、`llm_reasoning_ms`），包含异步 `PredictTurn` 与 `ClassifyBackchannel` 调度、**安全推测执行（`prefetch.go`）**、**预缓存 PCM 填充语（`filler.go`）**、**可打断工具调用（`tools.go`）**、打断取消与上下文截断（`PlayoutAck`）、`[[END_CALL]]` 自动挂断与 `[interrupted]` 幻觉标记兜底过滤。
- `internal/telephony`：**Twilio Media Streams** WebSocket 适配器（8 kHz μ-law 编解码、自动重采样桥接与打断 `clear` 指令）。
- `internal/telemetry`：事件 Schema（6.3）、JSONL 时间线、运行 Manifest，以及无外部依赖的 **Prometheus `/metrics`** 指标导出器（`internal/telemetry/prom.go`，已挂载至 `cmd/server`）。
- `internal/rtc`、`internal/live` 与 `web/`：支持 **Pion WebRTC（Opus 20ms + 浏览器原生 AEC3 + 平滑音量渐变）** 与 WebSocket 双传输层，以及内嵌浏览器测试页（15 阶 Hann 窗 FIR 抗混叠重采样 `web/mic-worklet.js`、16 kHz AudioWorklet 播放器 `web/player-worklet.js`、实时语种切换）。
- `internal/pacer`：共享 5 ms **哈希时间轮**节拍器（零分配守卫）。
- `internal/provider/{deepgram,openai,cartesia}`：真实服务商流式适配器与时钟驱动 Mock。
- `eval/`、`cmd/{server,replay,calibrate,synthpause,llmprobe}`、`bench/`、`scripts/`：标注规范、评分器（PIR、Response Gap、Excess Wait、FBR、打断召回）、G1 校准器、模型/数据集拉取脚本与 Docker 启停脚本。

## 快速开始

### 本地 Go 检查与合成基线

```sh
make            # gofmt 检查、go vet、竞态测试
make bench-allocs
make baseline   # 合成停顿集 + fixed-500 ms 基线
make smoke      # Tier-A 冒烟测试
make web-test   # 浏览器 PCM/重采样/缓冲逻辑单测
```

需要 Go 1.24+（核心编排与媒体管线仅依赖标准库，WebRTC 传输层使用 `github.com/pion/webrtc/v4`）。

### Docker 一键运行（Silero VAD v5 + Smart Turn v3.2 + LiveKit Turn Detector）

```sh
# 1. 下载全部模型至 ./models/（内置大文件 16 线程并行下载、失败重试、已存在自动跳过）
./scripts/fetch_models.sh
# 可选按需下载：--silero-only | --smart-turn-only | --text-eou-intl | --text-eou-en | --no-text-eou | --force

# 2. 复制并填写 .env 凭证与策略配置
cp .env.example .env

# 3. 构建并启动 inference-worker (--onnx) 与 voxflow-server (--silero)
./scripts/voxflow.sh rebuild --onnx --silero
# 浏览器打开 127.0.0.1:8080 点击 "Start call" 开始通话
```

### 复现 Phase 1 G1 校准

```sh
# 拉取中英全量 livekit/eot-bench-data（2,088 条 -> eval/datasets/eot-bench/）
python3 scripts/fetch_eot_bench.py --mode api --langs en zh

# 运行校准后的 dynamic_prob 并与锁定基线 fixed-500ms 对比
docker compose run --rm -v "$(pwd)/eval:/app/eval:ro" --entrypoint /bin/sh voxflow-server -c \
  "voxflow-replay -dataset /app/eval/datasets/eot-bench/manifest.json \
     -config /app/eval/configs/dynamic_prob_conservative.json \
     -out /app/out/eot-full-silero-conservative \
     -vad-strategy silero -silero-model /models/silero_vad.onnx \
     -infer-sock /run/voice/infer.sock -ann-asr && \
   voxflow-calibrate -baseline /app/out/eot-full-fixed500/scores.json \
     -candidate /app/out/eot-full-silero-conservative/scores.json"
```

## 分层配置说明

配置遵循 12-Factor 优先级（越靠后优先级越高）：

1. 编译内置默认值（`internal/config.Default()`）
2. 可选 JSON 配置文件（`-config` 或 `VOXFLOW_CONFIG`，严格校验未知字段，见 `config.example.json`）
3. 环境变量覆盖（所有 API Key 与 `VOXFLOW_TOKEN` 仅支持环境变量，绝不落盘 JSON 或明文日志，见 `.env.example`）
4. 启动阶段 Fail-Fast 校验（`Config.Validate()`）

常用环境变量：

- **连续响应度控制**：`VOXFLOW_RESPONSIVENESS`（`0.0` 最耐心 ～ `1.0` 最敏捷，默认 `0.5`）—— 单一连续参数平滑插值端点判停与打断基线；通话中由语言无关的 `SessionAdapter` 和 SNR 自适应 `EchoGate` 在线动态微调。
- **服务商（注册表驱动）**：`VOXFLOW_ASR_PROVIDER`（`auto` | `gladia` | `deepgram`）、`GLADIA_API_KEY`、`DEEPGRAM_API_KEY`、`VOXFLOW_LANGUAGE`（`multi` 或任意 BCP-47 标签）、`OPENAI_API_KEY`、`OPENAI_MODEL`、`OPENAI_BASE_URL`、`OPENAI_PROVIDER`、`OPENAI_ENABLE_THINKING`、`VOXFLOW_TTS_PROVIDER`（`auto` | `cartesia` | `openai`）、`CARTESIA_API_KEY`、`CARTESIA_VOICE_ID`、`CARTESIA_MAX_BUFFER_DELAY_MS`
- **自动探测的 VAD / 端点 / 打断**：VAD（有模型且编译了 ONNX 运行时用 `silero`，否则自动退回 `energy`）、端点判停（检测到推理 worker socket 用 `dynamic_prob`，否则用 `dynamic_lexical`）和打断（固定 `two_stage`）均自动选择，不再对外暴露策略枚举。可选微调：`VOXFLOW_ENABLE_SILERO_ONNX`（`0` | `1`）、`VOXFLOW_SILERO_MODEL_PATH`、`VOXFLOW_VAD_MIN_SILENCE_MS`、`VOXFLOW_ENABLE_PREFETCH`（`0` | `1`）、`VOXFLOW_P_PREFETCH`（默认 `0.60`）、`VOXFLOW_FILLER_DIR`、`VOXFLOW_FILLER_DELAY_MS`（默认 `0` 禁用）、`VOXFLOW_WEBRTC_PORT`、`VOXFLOW_WEBRTC_NAT_1TO1_IP`
- **推理 Worker**：`VOXFLOW_INSTALL_ONNX`（`0` | `1`）、`INFER_BACKEND`（`auto` | `smart_turn_onnx` | `heuristic`）、`INFER_WORKERS`（默认 `1`，设为 `>1` 启用多进程 UDS 池化）、`SMART_TURN_MODEL_PATH`、`TEXT_EOU_MODEL_DIR`、`BACKCHANNEL_MODEL_DIR`（可选多语言 ONNX 打断/附和词分类模型目录）、`INFER_ESCAPE_PHRASES`（可选业务级逗号分隔逃生短语）、`VOXFLOW_INFER_SOCKET`
- **服务与日志**：`TZ`、`VOXFLOW_ADDR`、`VOXFLOW_PORT`、`VOXFLOW_MAX_CALLS`、`VOXFLOW_MAX_CALL_MINUTES`、`VOXFLOW_TOKEN`、`VOXFLOW_LOG_LEVEL`、`VOXFLOW_LOG_FORMAT`

### 可观测性（`log/slog`）

服务日志采用 Go 标准库 `log/slog`，预绑定 `call_id` / `turn` / `gen` 字段，使用静态 `snake_case` 事件名与强类型属性（由 `.golangci.yml` 强制检查）。核心事件包括：

- `voxflow_listening`、`infer_timeout_calibrated`、`call_started`、`client_meta`、`language_switched`、`auto_hangup`、`call_ended`
- `turn_evaluated`（`eou_prob`、`audio_prob`、`text_prob`、`infer_ms`、`audio_infer_ms`、`text_infer_ms`、`queue_ms`、`user_text`、`model_version`）、`adaptive_tuned`、`inference_degraded`（WARN）
- `turn_discarded`（空文本 WARN）、`turn_committed`、`generation_cancelled`（WARN）
- `llm_timing`、`tts_request_sent`、`tts_first_audio`、`turn_summary`

## 与设计文档的已知差异

1. 在 6.3 事件列表中新增了 **`TurnCommitted`** 事件，用于支持 7.3 指标中的 `commit_ts`。
2. **状态表**：补充了 `Listening + NoSpeechTimeout -> Thinking`；`Thinking + LateContinuation` 固定迁移至 `Listening`。
3. **服务商接口采用回调模式**（`sink func(...)`）而非 channel，确保虚拟时钟回放单线程且完全确定。
4. **配置采用 JSON + 环境变量**（`internal/config`、`config.example.json`、`.env.example`，不引入 YAML 依赖）。
5. **服务端重采样**：离线 WAV 读取（`LoadWAV16k`）保持 16 kHz 约定；8 kHz 电话链路已在 `internal/audio/resample.go`（G.711 μ-law/A-law + 16 kHz 多相 FIR 重采样）与 `internal/telephony/twilio.go` 中实现，浏览器端仍通过 `web/mic-worklet.js` 15 阶 FIR 完成前端重采样。

## 目录结构

```text
README.md / README.zh-CN.md                         中英文项目文档
docs/roadmap-v3.md                                  P0/P1/P2 演进路线图与后续规划
cmd/{server,replay,calibrate,synthpause,llmprobe}   实时服务、离线回放与校准工具
config.example.json                                 JSON 分层配置模板
.env.example                                        Docker Compose 环境变量模板
docker-compose.yml / Dockerfile                     双容器编排（Go 服务 + Python 推理 Worker）
inference-worker/                                   Python UDS Worker（多进程池 + Smart Turn v3.2 + 单测）
scripts/                                            voxflow.sh、fetch_models.sh、fetch_eot_bench.py
web/                                                内嵌浏览器测试客户端（AudioWorklet + FIR）
internal/                                           clock audio vad state arbiter session pacer
                                                    provider telemetry telephony experiment replay
                                                    config live rtc ws chunker inference
eval/{schema,dataset,datasets,configs,scorers,calibrate,synth}
bench/                                              Tier-A 冒烟测试
proto/                                              inference.proto
.golangci.yml                                       golangci-lint v2（含 sloglint）规范
```
