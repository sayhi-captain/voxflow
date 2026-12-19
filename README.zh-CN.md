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
| **Phase 2** | 全双工打断仲裁（`ClassifyBackchannel`）、取消/淡出/清缓冲、模拟用户（SimUser）、Pion WebRTC | 下一阶段 |
| **Phase 3** | 意图快路径（`Embed`）与安全推测执行 | 未开始 |
| **Phase 4** | 规模化扩展、多语言文本 EOU 融合（`text_prob`）与推理调优 | 未开始 |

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

    subgraph Worker["inference-worker (Python Sidecar，UDS 通信)"]
        ST["Smart Turn v3.2 CPU int8 ONNX (audio_prob)"]
        TextEOU["规划中：多语言文本 EOU 模型 (text_prob)"]
        BC["规划中 Phase 2：Backchannel / Embed"]
    end

    Mic --> Reframe
    Reframe --> VAD
    Reframe --> ASR
    VAD -->|"VADSpeechStart / VADSpeechEnd"| Session
    ASR -->|"Partial / Final 转录文本"| Session
    Session -->|"PredictTurn (UDS /run/voice/infer.sock，150ms 预算)"| ST
    ST -->|"eou_prob (audio_prob)"| Arbiter
    TextEOU -.->|"后续 text_prob 融合"| Arbiter
    Session --> Clf
    Clf -->|"告别词收紧 / 报数字延长"| Arbiter
    Arbiter -->|"TurnCommitted"| Session
    Session --> LLM --> Chunker --> TTS --> Spk
```

## 技术与模型选型

| 层级 | 当前选型 | 备选方案 | 选型理由与扩展性 |
| :-- | :-- | :-- | :-- |
| **VAD（语音活动检测）** | **Silero VAD v5**，通过 Go CGO + 官方 `libonnxruntime` 进程内直调（`-tags silero_onnx`，`internal/vad/silero_onnx.go`） | 纯 Go 能量阈值 VAD（保留为默认兜底）；Python worker RPC 方案 | 每 `32 ms` 帧亚毫秒级执行，无 UDS 跨进程开销；`go.mod` 保持纯标准库零三方依赖；关闭 `VOXFLOW_ENABLE_SILERO_ONNX=0` 仍可零 CGO 构建 Alpine 镜像。 |
| **声学轮次判停（EOU）** | **Smart Turn v3.2 CPU int8 ONNX**（`8.3 MB`，Whisper Tiny 编码器，`inference-worker/server.py` 内置纯 NumPy `80x800` Slaney log-Mel 特征提取） | PyTorch/Transformers 运行时；纯启发式兜底 | 镜像无需安装 `torch`/`transformers`；CPU 实测推理延迟 **P50=57 ms / P95=79 ms / P99=107 ms**，远低于 150 ms 预算；原生支持 23 种语言。 |
| **端点判停策略** | **`dynamic_prob`**（`internal/arbiter`）：将 `eou_prob` 在 `[p_lo, p_hi]` 线性映射到 `[w_min, w_max]`，叠加 `w_max_digit_ms`（2500 ms）与 `TerminalSamples` 上限（450 ms） | 固定静音（`fixed-500ms`）；纯词法规则（`dynamic_lexical`） | 打分模型与决策状态机解耦，基于采样时钟确定性执行；推理超时或异常时自动降级兜底。 |
| **文本 / 告别判定** | 可插拔 `arbiter.TurnClassifier` 接口（Phase 1 默认：`LexicalClassifier`） | **推荐升级**：多语言文本 EOU 模型（如 LiveKit Turn Detector / Qwen2.5-0.5B ONNX）通过 `text_prob` 融合；**低内存备选**：轻量多语言分类/向量模型（`multilingual-e5-small` / `mDeBERTa-v3-xnli`，~100 MB，10–30 ms） | 文本 EOU 模型具备多轮上下文感知与语法完整度判断能力，可彻底替代词表规则；在内存极紧或仅需离散告别/意图分类时，轻量分类/向量模型更具性价比。 |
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

## 当前已实现模块

- `internal/clock`：真实时钟与**虚拟时钟**（按到期时间严格排序，保证回放逐比特可复现）。
- `internal/audio`：512 采样 / 20 ms **重分帧器**、16 秒**原始音频环形缓冲**、缓冲池与 WAV 读写（零分配守卫）。
- `internal/vad`：按 tick 批处理的 `Engine`、带**声学真值时间戳**的迟滞状态机、`energy`（RMS + ZCR 嘶声抑制）以及进程内 **Silero VAD v5** ONNX 运行器（`internal/vad/silero_onnx.go`，构建标签 `silero_onnx`）。
- `internal/state`：完整的 4.6 状态迁移表与 **`turn_id` / `gen_id`** 双代际校验。
- `internal/arbiter`：`Endpoint`（`TextAware`、`ProbAware`）与可插拔 `TurnClassifier` 策略工厂（`fixed`、`dynamic_lexical`、`dynamic_prob`）。
- `internal/inference` 与 `inference-worker/`：带单次超时预算（`150 ms`）的 UDS/TCP 推理客户端，以及支持 `heuristic` 和 `smart_turn_onnx` 的 Python Sidecar。
- `internal/chunker`：可配置的流式句子/子句切分器，用于压低 TTS 首包延迟。
- `internal/config`：零三方依赖的分层配置加载（编译默认值 -> 可选 JSON 文件 -> 环境变量覆盖 -> 启动即校验），`Secret` 字段通过 `slog.LogValuer` 自动脱敏。
- `internal/session`：单通会话编排，输出标准五阶段时延指标（`s1_endpoint_ms`、`s3_route_ms`、`s4_llm_ttft_ms`、`s4_first_sentence_ms`、`s5_tts_ttfb_ms`、`llm_reasoning_ms`），包含异步 `PredictTurn` 调度、`turn_evaluated` / `inference_degraded` 日志、迟到续说处理、`ASRFinal` 兜底、`[[END_CALL]]` 自动挂断与播音后回声保护。
- `internal/live` 与 `web/`：WebSocket 服务与内嵌浏览器测试页（15 阶 Hann 窗 FIR 抗混叠重采样 `web/mic-worklet.js`、16 kHz AudioWorklet 播放器 `web/player-worklet.js`、实时语种切换）。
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

需要 Go 1.24+，无任何第三方 Go 依赖（`go.mod` 仅使用标准库）。

### Docker 一键运行（Silero VAD v5 + Smart Turn v3.2 ONNX）

```sh
# 1. 下载 Silero VAD v5 与 Smart Turn v3.2 ONNX 模型至 ./models/
./scripts/fetch_models.sh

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

- **服务商**：`DEEPGRAM_API_KEY`、`DEEPGRAM_MODEL`（`nova-3`）、`DEEPGRAM_LANGUAGE`（`en-US`）、`OPENAI_API_KEY`、`OPENAI_MODEL`、`OPENAI_BASE_URL`、`OPENAI_PROVIDER`、`OPENAI_ENABLE_THINKING`、`CARTESIA_API_KEY`、`CARTESIA_VOICE_ID`、`CARTESIA_MODEL`（`sonic-3`）
- **VAD**：`VOXFLOW_ENABLE_SILERO_ONNX`（`0` | `1`）、`VOXFLOW_VAD_STRATEGY`（`energy` | `silero`）、`VOXFLOW_SILERO_MODEL_PATH`、`VOXFLOW_MIN_SPEECH_MS`（`128`）、`VOXFLOW_VAD_MIN_SILENCE_MS`（默认 `224`，Silero 建议 `128`）、`VOXFLOW_VAD_CENTER_DB`（`-28`）
- **端点判停**：`VOXFLOW_ENDPOINT_STRATEGY`（`dynamic_prob` | `dynamic_lexical` | `fixed`）、`VOXFLOW_P_HI`、`VOXFLOW_P_LO`、`VOXFLOW_W_MIN_MS`、`VOXFLOW_W_MAX_MS`、`VOXFLOW_W_MAX_DIGIT_MS`（`2500`）、`VOXFLOW_FIXED_SILENCE_MS`（`750`）、`VOXFLOW_HESITATION_SILENCE_MS`（`1200`）、`VOXFLOW_TERMINAL_SILENCE_MS`（`450`）
- **推理 Worker**：`VOXFLOW_INSTALL_ONNX`（`0` | `1`）、`INFER_BACKEND`（`heuristic` | `smart_turn_onnx`）、`SMART_TURN_MODEL_PATH`、`VOXFLOW_INFER_SOCKET`、`VOXFLOW_INFER_TIMEOUT_MS`（`150`）
- **服务与日志**：`TZ`、`VOXFLOW_ADDR`、`VOXFLOW_PORT`、`VOXFLOW_MAX_CALLS`、`VOXFLOW_MAX_CALL_MINUTES`、`VOXFLOW_TOKEN`、`VOXFLOW_LOG_LEVEL`、`VOXFLOW_LOG_FORMAT`

### 可观测性（`log/slog`）

服务日志采用 Go 标准库 `log/slog`，预绑定 `call_id` / `turn` / `gen` 字段，使用静态 `snake_case` 事件名与强类型属性（由 `.golangci.yml` 强制检查）。核心事件包括：

- `voxflow_listening`、`call_started`、`client_meta`、`language_switched`、`auto_hangup`、`call_ended`
- `turn_evaluated`（`eou_prob`、`audio_prob`、`text_prob`、`infer_ms`、`queue_ms`、`model_version`）、`inference_degraded`（WARN）
- `turn_discarded`（空文本 WARN）、`turn_committed`、`generation_cancelled`（WARN）
- `llm_timing`、`tts_request_sent`、`tts_first_audio`、`turn_summary`

## 与设计文档的已知差异

1. 在 6.3 事件列表中新增了 **`TurnCommitted`** 事件，用于支持 7.3 指标中的 `commit_ts`。
2. **状态表**：补充了 `Listening + NoSpeechTimeout -> Thinking`；`Thinking + LateContinuation` 固定迁移至 `Listening`。
3. **服务商接口采用回调模式**（`sink func(...)`）而非 channel，确保虚拟时钟回放单线程且完全确定。
4. **配置采用 JSON + 环境变量**（`internal/config`、`config.example.json`、`.env.example`，不引入 YAML 依赖）。
5. **服务端入口重采样暂未实现**（`LoadWAV16k` 仅接收 16 kHz WAV）；浏览器端通过 `web/mic-worklet.js` 中的 15 阶 FIR 低通滤波器在前端完成重采样。后续对接 8 kHz 传统电话链路时需补充服务端重采样。

## 目录结构

```text
README.md / README.zh-CN.md                         中英文项目文档
cmd/{server,replay,calibrate,synthpause,llmprobe}   实时服务、离线回放与校准工具
config.example.json                                 JSON 分层配置模板
.env.example                                        Docker Compose 环境变量模板
docker-compose.yml / Dockerfile                     双容器编排（Go 服务 + Python 推理 Worker）
inference-worker/                                   Python UDS Worker（Smart Turn v3.2 ONNX + 单测）
scripts/                                            voxflow.sh、fetch_models.sh、fetch_eot_bench.py
web/                                                内嵌浏览器测试客户端（AudioWorklet + FIR）
internal/                                           clock audio vad state arbiter session pacer
                                                    provider telemetry experiment replay config live
                                                    ws chunker inference
eval/{schema,dataset,datasets,configs,scorers,calibrate,synth}
bench/                                              Tier-A 冒烟测试
proto/                                              inference.proto
.golangci.yml                                       golangci-lint v2（含 sloglint）规范
```
