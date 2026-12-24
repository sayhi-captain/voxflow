# voxflow

<p align="center">
  <a href="./README.md">English</a> | <strong>简体中文</strong>
</p>

基于 Go + Python 的全双工语音编排内核与离线评测框架，面向低延迟 VAD（语音活动检测）、声学/语义轮次判停（EOU）、全双工打断仲裁（Barge-in）以及基于虚拟时钟的可复现基线校准。

> **本地个人学习与许可声明**：本项目**严格仅限本地个人学习与技术研究使用，不发布、不商用、不对外分发任何模型权重或蒸馏派生模型**。所引用的第三方模型权重仍受其各自上游许可协议约束；特别是 `livekit/turn-detector` 受 LiveKit Model License 约束（条款禁止在 LiveKit Agents 之外单独使用，并禁止使用其输出开发或改进其他模型，且无个人/学术例外）。任何涉及该模型的本地实验均严格限于个人本地环境、永不对外发布；如需对外使用或分发，请通过 `TEXT_EOU_MODEL_DIR=off` 关闭文本模型（仅使用纯声学模式）。

## 项目进度

| 阶段 | 范围 | 状态 |
| :-- | :-- | :-- |
| **Phase 0** | 基础内核、虚拟时钟确定性回放、合成停顿基线与 Tier-A 冒烟测试 | **已完成** |
| **Phase 0+** | 实时通话链路：WebSocket + 浏览器客户端（FIR 抗混叠重采样、AudioWorklet 播放器）+ Deepgram / OpenAI 兼容 LLM（厂商 thinking 方言与 400 自动回退）/ Cartesia + 词法动态判停 + `log/slog` 结构化遥测 + 分层配置 | **已完成**（端到端实测通过） |
| **Phase 1** | 停顿处理垂直闭环：进程内 Silero VAD v5（CGO + ONNX Runtime 有界会话池）、Python `inference-worker`（Smart Turn v3.2 int8 ONNX，UDS 通信）、`dynamic_prob` 判停（`W(p)`、`w_max_digit_ms`、可插拔 `TurnClassifier`）、`eval/calibrate` 与中英全量 `livekit/eot-bench-data` G1 校准 | **已完成（G1 PASS：PIR -67.9%，Gap P50 -64.0 ms）** |
| **Phase 2** | 全双工打断仲裁（两阶段软暂停 `duck`/`resume`/`flush`、`EchoGate`、逃生钩子、`/v1/classify_backchannel`）、上下文按播报进度截断、Pion WebRTC（Opus 20ms + RTCP/NACK 拦截器 + 瞬断宽限重连 + 浏览器原生 AEC3）、双工回放与 G2 校准（[设计文档](./docs/phase2-barge-in-design.zh-CN.md)） | **已完成（G2 PASS：Recall 100%，FBR 0.0%，Stop P50 136 ms / P95 200 ms）** |
| **Phase 3** | 低延迟 P0 闭环：安全推测执行（`EnablePrefetch` / `PPrefetch`，配置工具时自动跳过零副作用预取）、预缓存 PCM 填充语（`FillerManager` / `FillerDelayMs`）、Cartesia `max_buffer_delay_ms` 调优、中英混说双工打断（`g2_codeswitch_test.go`）与 G2-CS 校准 | **P0 已完成（G2-CS PASS）；详见 [架构演进路线图](./docs/phase3-roadmap.zh-CN.md)** |
| **Phase 4** | 多语言文本 EOU 动态融合（`text_prob`，LiveKit Turn Detector `v0.4.1-intl` + Smart Turn 按 ASR 置信度与语种支持度动态加权）、语言无关会话内在线自适应（`SessionAdapter`）、P1 可打断工具调用（含同步副作用回滚审计）、多进程 `inference-worker`（`INFER_WORKERS`）+ 鉴权保护的 Prometheus `/metrics`、8 kHz G.711 电话重采样与 Twilio Media Streams 适配器 | **已完成** |
| **Phase 5** | 去硬编码与通用多语言全双工引擎重构：全面移除 Go/Python 双端硬编码中英词表，落地语言无关声学/结构打断分类器与可插拔多语言 ONNX 分类模型（`BACKCHANNEL_MODEL_DIR`）、SNR 自适应 `EchoGate`、连续 `VOXFLOW_RESPONSIVENESS` `[0.0, 1.0]` 控制、全 Unicode 脚本语言识别与通用流式分句、标点不敏感推测预取、Cartesia 词级时间戳精确截断（`add_timestamps`）、`VOXFLOW_FILLER_DIR` 实时加载与零 Base64 二进制 UDS 推理协议（`/v1/predict_turn_bin`） | **已完成** |
| **Phase 6** | **路线 A：推理效率与紧凑双头多语言语义模型**——Slice 6.1 落地 `HybridEOUPredictor` 声学置信度短路门控（`INFER_TEXT_EOU_SKIP_LOW/HIGH` + 尾随数字旁路保护）与 `ONNXBackchannelClassifier` 灰区前置过滤；Slices 6.2–6.4 将以单个 `< 100 MB` INT8 多语言双头编码器（`mmBERT-small` / `mDeBERTa-v3-xs`）合并替代 378 MB `Qwen2.5-0.5B` 与独立 Backchannel ONNX（[迭代方案](./docs/phase6-compact-eou-backchannel-plan.zh-CN.md)） | **Slice 6.1 已完成；Slices 6.2–6.4 规划中** |

## 整体架构

<p align="center">
  <img alt="voxflow 整体架构图" src="./docs/assets/architecture-zh-light.svg#gh-light-mode-only" width="100%">
  <img alt="voxflow 整体架构图" src="./docs/assets/architecture-zh-dark.svg#gh-dark-mode-only" width="100%">
</p>

**一图读懂全双工通话闭环：**

- **听清并判断说完没（`01 → 02 → 03`）**：客户端音频经回声门控与进程内 Silero VAD 过滤后进入流式 ASR；核心仲裁通过本地二进制 UDS 并行调用 Python 推理 Worker，结合声音停顿韵律与语义完整度动态决定何时接话，避免慢语速或报号时误抢话。
- **随时打断不误伤（`03 ↔ 05 → 01`）**：AI 播报期间若检测到持续人声，先下发 `duck` 轻柔压低音量；若判定为“嗯/对”等附和词则 `resume` 无缝续播，若确认为真实打断则立刻 `flush` 停播、取消上游生成并按词级播报进度截断历史上下文。
- **削平外部接口抖动（`03 → 04 → 01`）**：通过严格零副作用的推测式 LLM 预取、`0 ms` 预缓存填充语与匀速哈希时间轮播控，将上游 ASR / LLM / TTS 的网络抖动与用户体感彻底解耦。

### 核心机制

- **话轮结束判断（EOU）与防抢话**：先运行声学停顿韵律模型（`Smart Turn v3.2`），通过 **低置信度短路门控与阈值重校准**（默认 `audio_prob <= 0.15` 直接短路跳过 0.5B 文本推理，`INFER_TEXT_EOU_ON_PARTIAL=0` 默认跳过未定稿 partial；高置信度端保持 `INFER_TEXT_EOU_SKIP_HIGH=1.0` 以保留语义否决能力，并配合 `INFER_TEXT_EOU_THRESH_SCALE=3.0`、`w_text=0.45`）调用 `LiveKit Turn Detector v0.4.1-intl`，再按 ASR 置信度、语种支持度与文本终态动态融合，并通过 `dynamic_prob` 线性映射至等待窗口 `[w_min, w_max]`。配合 `450 ms` 音文同步屏障（缓存 `audio_prob` 等待 ASR 终稿复判）、通用尾随数字延长（`w_max_digit_ms`）与无语种依赖的 `SessionAdapter` 在线适应，在降本提速的同时避免慢语速停顿或报号时的误抢话。
- **两阶段全双工打断与附和词/逃生词仲裁**：在 `Speaking` 期间，通过回声门控且持续达到 `OnsetGateMs` 的语音会先进入 `InterruptPending` 并下发 `duck` 软暂停（保持 `genCtx` 存活）。Stage 2 并行执行可选业务逃生钩子（`EscapeMatcher` / `INFER_ESCAPE_PHRASES`）、`ClassifyBackchannel`（`<= 80 ms` 预算，零硬编码声学/结构分类或带灰区前置过滤的可插拔 ONNX）与持续说话兜底（`DLongMs`）：附和词/噪声执行 `resume` 无缝续播；真实打断则原子取消 LLM/工具/TTS、下发 `10 ms` 淡出 `flush`、将叠声 ASR 无损晋升为下一轮首段，并基于 `PlayoutAck` 与 Cartesia 词级时间戳精确截断 `s.hist`。
- **语音检测与 SNR 自适应 `EchoGate`**：进程内通过有界 CGO ONNX 会话池直调 Silero VAD v5（`32 ms` 帧亚毫秒级，支持零 CGO 能量 VAD 兜底）。`EchoGate` 持续追踪环境底噪、人声峰值与 `Pacer` 回传的参考播报能量，在过滤扬声器回声漏音的同时保留耳机、免提与 8 kHz 电话场景下的双讲灵敏度。
- **消除三方厂商耗时与抖动对听说体验的影响**：全链路采用端到端流式管线（LLM SSE 逐 token 经首子句分句器实时推入流式 TTS），配合严格零副作用的推测式 LLM 预取（`eou_prob >= 0.60`）、应对长尾/工具耗时的 `0 ms` 预缓存 PCM 填充语、Cartesia `max_buffer_delay_ms` 缓冲调优、WebSocket 连接池（`internal/ws/pool.go`）与通话启动预热、空闲自动挂起且有界追赶的哈希时间轮 `Pacer`，以及带 `asrRing` 音频重放的异步 ASR 重连与 ASR/LLM/TTS 统一熔断主备切换，将三方接口抖动与断连与用户体感彻底解耦。

## 技术与模型选型

| 层级 | 当前选型 | 备选方案 | 选型理由与扩展性 |
| :-- | :-- | :-- | :-- |
| **VAD（语音活动检测）** | **Silero VAD v5**，通过 Go CGO + 官方 `libonnxruntime` **有界会话池**进程内直调（`-tags silero_onnx`，`internal/vad/silero_onnx.go`） | 纯 Go 能量阈值 VAD（保留为默认兜底）；Python worker RPC 方案 | 每 `32 ms` 帧亚毫秒级执行，消除并发通话下的全局互斥锁争用与 UDS 跨进程开销；关闭 `VOXFLOW_ENABLE_SILERO_ONNX=0` 仍可零 CGO 构建 Alpine 镜像。 |
| **声学轮次判停（EOU）** | **Smart Turn v3.2 CPU int8 ONNX**（`8.3 MB`，Whisper Tiny 编码器，`inference-worker/server.py` 内置纯 NumPy `80x800` Slaney log-Mel），走 **HTTP/1.1 长连接零 Base64 二进制 UDS**（`/v1/predict_turn_bin`），配合按 ORT 会话加锁与不可变 `PredictResult` | PyTorch/Transformers 运行时；纯启发式兜底 | 无需安装 `torch`/`transformers`；CPU 实测推理延迟 **P50=57 ms / P95=79 ms / P99=107 ms**；原生支持 23 种语言。 |
| **端点判停策略** | **`dynamic_prob`**（`internal/arbiter`）：将 `eou_prob` 在 `[p_lo, p_hi]` 线性映射到 `[w_min, w_max]`，叠加通用 Unicode 数字听写检测（`w_max_digit_ms`）与可选业务 `TurnClassifier` 扩展口 | 固定静音（`fixed-500ms`）；词法规则（`dynamic_lexical`） | 零硬编码语种词表；打分模型与采样时钟确定性状态机解耦，异常自动降级兜底。 |
| **文本 / 语义 EOU（`text_prob`）** | **LiveKit Turn Detector (`v0.4.1-intl`)** INT8 ONNX（`378 MB`，Qwen2.5-0.5B，14 语种，纯 `onnxruntime` + `tokenizers`），默认启用 **重校准门控与融合**（`skip_low=0.15`、`skip_high=1.0`、`w_text=0.45`、`thresh_scale=3.0`；GPU 场景设 `0.0`/`1.0` 可恢复全量并行）并按 **ASR 置信度与语种支持度动态融合** | 轻量纯英文版 `v1.2.2-en`；纯声学模式（`TEXT_EOU_MODEL_DIR=off`）；**Phase 6 路线 A 紧凑双头编码器**（`< 100 MB`） | 在明确句中续说（`audio_prob <= 0.15`）时短路跳过 0.5B 推理，同时保留高 `audio_prob` 语义否决与重校准概率；Phase 6 规划迁移至单编码器双头模型（见 [路线 A](./docs/phase6-compact-eou-backchannel-plan.zh-CN.md)）。 |
| **附和词 / 打断仲裁** | **两阶段 `BargeArbiter`**（SNR 自适应 `EchoGate`、可选业务 `EscapeMatcher` 钩子）+ 带 **灰区前置过滤** 的可插拔 **`ONNXBackchannelClassifier`**（`BACKCHANNEL_MODEL_DIR`）或零权重语言无关 `UniversalBackchannelClassifier` | 纯 VAD 硬打断（`vad_only`） | 零硬编码语种词表；明确打断/逃生短语跳过模型推理，在 EN、ZH、JA、KO、DE、FR、ES、AR、HI 及混说场景下表现一致。 |
| **媒体传输与前端客户端** | **Pion WebRTC**（Opus 20ms、默认 RTCP/NACK 拦截器、串行化 ICE Restart、12s 瞬断宽限重连、浏览器原生 AEC3）+ WebSocket 回退；前端按 ES 模块拆分（`web/{app,waveform,transport,arch-graph,inspector,i18n}.js`），支持中英双语 UI、实时架构图与交互式 Trace 检视 | 纯 WebSocket PCM | 消除 TCP 队头阻塞，完整保留 Chrome AEC3，并在短暂网络抖动时自动恢复。 |
| **会话内自适应** | **`SessionAdapter`**（`internal/arbiter/adaptive.go`）：基于纯行为/停顿统计（`pauseEMA`、`LateContinuation`、连续 `d_long`、`BargeResume`）在线微调 `WMaxMs`、`DLongMs` 与 `BCThreshold` | 全局静态 `.env` 阈值 | 完全语言无关，零额外算力开销，按通话独立适应并在挂断后重置。 |
| **评测基准套件** | **`livekit/eot-bench-data`**（中英全量 2,088 条对话、2,516 个停顿片段，用于 G1）+ 虚拟时钟确定性双工套件（**G2**、**G2-CS**、**G2-ML**、**G3**） | 合成停顿集（`cmd/synthpause`，用于管线回归） | 虚拟时钟逐比特可复现，带数据集 manifest 哈希与零抖动 CI 门禁。 |
| **ASR / LLM / TTS** | Gladia / Deepgram `nova-3` / OpenAI 兼容流式 LLM（支持可打断工具调用）/ Cartesia `sonic-3.6`（默认开启词级时间戳）与 Deepgram `aura`/`flux` 流式 TTS（WS 连接池） | 任意实现 `internal/provider` 接口的服务商 | 全流式接入，支持声明式按语种最低成本模型路由（`internal/provider/capabilities.go`）、ASR/LLM/TTS 统一熔断降级、通话启动预热、多厂商 thinking 方言控制与分块 ASR 重连音频重放。 |

## Phase 1 G1 门禁校准结果

基于 **`livekit/eot-bench-data`** 的 **70% 分层隔离测试集**（`1,462` 条 = `1,221` 英文 + `241` 中文，`1,810` 个停顿区间，虚拟时钟，`-ann-asr -require-text`，`quality=ok`；所有融合与阈值调参严格在独立的 30% `eot_dev.json` 开发集上完成）。
G1 门禁要求：相对锁定基线 `fixed-500ms`，PIR 相对降幅 **`>= 50.0%`**，且中位响应间隔（Response Gap P50）增量 **`<= +100.0 ms`**。

| 实验组 | 关键配置 | 总体 PIR（EN / ZH） | PIR 相对降幅 | Gap P50 / P95 | G1 判定 |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `fixed-500ms`（锁定基线） | `fixed_silence_ms=500` | `0.398`（`0.445` / `0.289`） | — | `425 / 521 ms` | 基线 |
| `audio-only`（`Smart Turn v3.2`） | `TEXT_EOU_MODEL_DIR=off`，`w_max=1500ms` | `0.122`（`0.109` / `0.152`） | `-69.5%` | `337 / 1609 ms` | **PASS** |
| `hybrid-default`（声学+文本默认） | `skip=0.15/0.92, w_text=0.65, scale=1.0` | `0.138`（`0.120` / `0.180`） | `-65.5%` | `329 / 1449 ms` | **PASS** |
| **`hybrid-recalibrated`（重校准）** | **`skip=0.15/1.0, w_text=0.45, scale=3.0, w_max=1350ms`** | **`0.117`（`0.107` / `0.141`）** | **`-70.6%`** | **`389 / 1481 ms`** | **PASS** |

- **重校准机制说明**：`turn-detector-v0.4.1-intl` 的 `languages.json` 阈值（`zh=0.0066`、`en=0.011`）属于高召回二值切分点而非 50% 概率中点。通过 `INFER_TEXT_EOU_THRESH_SCALE=3.0` 重校准并配合 `INFER_TEXT_EOU_SKIP_HIGH=1.0`、`INFER_TEXT_EOU_WEIGHT=0.45` 与 `w_max=1350ms`，可消除句中停顿的误提权，在隔离测试集上同时优于纯声学基线（总体 PIR、EN PIR、ZH PIR `-7.3%`，以及整体 P95 `-128 ms`、中文 P95 `-154 ms`）。

- 全量 4,977 次 Smart Turn v3.2 CPU 推理延迟：**P50 = 57 ms**，**P95 = 79 ms**，**P99 = 107 ms**，降级率仅 **0.24%**（12 / 4,989）。
- 仓库 `eval/configs/` 内置两套校准预设：
  - `eval/configs/dynamic_prob_conservative.json`（`p_hi=0.92, p_lo=0.60, w_min=300ms`）：保守防抢话（G1 PASS）。
  - `eval/configs/dynamic_prob_balanced.json`（`p_hi=0.92, p_lo=0.60, w_min=200ms`）：低延迟均衡，同样可通过 G1。

## Phase 2 G2 门禁校准结果

基于虚拟时钟中英双工打断基准套件（`eval/calibrate/g2_test.go`，覆盖逃生钩子、真实打断纠正、中英文附和词及非语音噪声），并支持通过 `voxflow-replay -barge-strategy` 与 `voxflow-calibrate -gate g2` 复现。
G2 门禁要求：`Interruption Recall >= 90%`、`FBR <= 10%`（且相对 `vad_only` 降幅 `>= 60%`）、`Time-to-Stop P50 <= 200 ms / P95 <= 300 ms`、`False-Interrupt Resume Rate >= 85%`。

| 实验组 | Interruption Recall | False Barge-in (FBR) | FBR 相对降幅 | Time-to-Stop P50 / P95 | 误打断恢复率 | G2 判定 |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| `vad_only`（基线） | `100.0%` | `100.0%` | — | `72.0 / 72.0 ms` | — | 基线 |
| **`two_stage`（两阶段 + Backchannel）** | **`100.0%`** | **`0.0%`** | **`-100.0%`** | **`136.0 / 200.0 ms`** | **`100.0%`** | **PASS** |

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

# 3. 构建并启动 inference-worker 与 voxflow-server（默认内置 ONNX + Silero 运行时）
./scripts/voxflow.sh rebuild
# 如需轻量/零 CGO 构建（不装本地模型运行时），可按需追加：--no-onnx | --no-silero | --no-models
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
- **服务商（注册表驱动与熔断主备）**：`VOXFLOW_ASR_PROVIDER`（`auto` | `gladia` | `deepgram`）、`GLADIA_API_KEY`、`DEEPGRAM_API_KEY`、`VOXFLOW_LANGUAGE`（`multi` 或任意 BCP-47 标签）、`OPENAI_API_KEY`、`OPENAI_MODEL`、`OPENAI_BASE_URL`、`OPENAI_PROVIDER`、`OPENAI_ENABLE_THINKING`、`VOXFLOW_TTS_PROVIDER`（`auto` | `cartesia` | `deepgram`）、`CARTESIA_API_KEY`、`CARTESIA_VOICE_ID`、`CARTESIA_MAX_BUFFER_DELAY_MS`、`DEEPGRAM_TTS_API_KEY`、`DEEPGRAM_TTS_MODEL`、`DEEPGRAM_TTS_VOICE`。可选自动主备降级覆盖（设为 `none` 可关闭自动探测）：`VOXFLOW_ASR_FALLBACK_{PROVIDER,API_KEY,MODEL,URL}`、`VOXFLOW_LLM_FALLBACK_{PROVIDER,API_KEY,MODEL,BASE_URL}`、`VOXFLOW_TTS_FALLBACK_{PROVIDER,API_KEY,MODEL,VOICE_ID,URL}`
- **自动探测的 VAD / 端点 / 打断**：VAD（有模型且编译了 ONNX 运行时用 `silero`，否则自动退回 `energy`）、端点判停（检测到推理 worker socket 用 `dynamic_prob`，否则用 `dynamic_lexical`）和打断（固定 `two_stage`）均自动选择，不再对外暴露策略枚举。可选微调：`VOXFLOW_ENABLE_SILERO_ONNX`（`0` | `1`）、`VOXFLOW_SILERO_MODEL_PATH`、`VOXFLOW_VAD_MIN_SILENCE_MS`、`VOXFLOW_ENABLE_PREFETCH`（`0` | `1`）、`VOXFLOW_P_PREFETCH`（默认 `0.60`）、`VOXFLOW_FILLER_DIR`、`VOXFLOW_FILLER_DELAY_MS`（默认 `0` 禁用）、`VOXFLOW_WEBRTC_PORT`、`VOXFLOW_WEBRTC_NAT_1TO1_IP`、`VOXFLOW_WEBRTC_TURN_SHARED_SECRET`、`VOXFLOW_WEBRTC_TURN_TTL_SEC`、`VOXFLOW_WEBRTC_DISCONNECT_GRACE_MS`（默认 `12000`）、`VOXFLOW_WEBRTC_CONNECT_TIMEOUT_MS`（默认 `15000`）
- **推理 Worker**：`VOXFLOW_INSTALL_ONNX`（`0` | `1`）、`INFER_BACKEND`（`auto` | `smart_turn_onnx` | `heuristic`）、`INFER_WORKERS`（默认 `1`，设为 `>1` 启用多进程 UDS 池化）、`INFER_SOCKET_MODE`（默认 `0660` UDS 权限）、`SMART_TURN_MODEL_PATH`、`TEXT_EOU_MODEL_DIR`（设为 `off` 切换纯声学模式）、`INFER_TEXT_EOU_ON_PARTIAL`（默认 `0`，跳过未定稿 partial 的文本 EOU 推理）、重校准默认 Hybrid 预设 `INFER_TEXT_EOU_SKIP_LOW`（`0.15`）、`INFER_TEXT_EOU_SKIP_HIGH`（`1.0`）、`INFER_TEXT_EOU_WEIGHT`（`0.45`）、`INFER_TEXT_EOU_VETO_THRESH`（`0.25`）、`INFER_TEXT_EOU_THRESH_SCALE`（`3.0`）、`BACKCHANNEL_MODEL_DIR`（可选多语言 ONNX 打断/附和词分类模型目录）、`INFER_ESCAPE_PHRASES`（可选业务级逗号分隔逃生短语）、`VOXFLOW_INFER_SOCKET`
- **服务、优雅摘流与安全**：`TZ`、`VOXFLOW_ADDR`、`VOXFLOW_PORT`、`VOXFLOW_MAX_CALLS`、`VOXFLOW_MAX_CALL_MINUTES`、`VOXFLOW_PRESTOP_DELAY_MS`（默认 `5000`）、`VOXFLOW_SHUTDOWN_TIMEOUT_MS`（默认 `30000`）、`VOXFLOW_DRAIN_TIMEOUT_MS`（`0` 表示对齐 `MaxCallMinutes`）、`VOXFLOW_TOKEN`（统一支持 `Authorization: Bearer <token>` 与 `?token=`，保护 `/ws`、`/rtc/*` 及 `/metrics`）、`VOXFLOW_LOG_LEVEL`、`VOXFLOW_LOG_FORMAT`

### 可观测性（`log/slog` 与 Prometheus `/metrics`）

服务日志采用 Go 标准库 `log/slog`，预绑定 `call_id` / `turn` / `gen` 字段，使用静态 `snake_case` 事件名与强类型属性（由 `.golangci.yml` 强制检查）。核心事件包括：

- `voxflow_listening`、`infer_timeout_calibrated`、`call_started`、`client_meta`、`language_switched`、`auto_hangup`、`call_ended`
- `turn_evaluated`（`eou_prob`、`audio_prob`、`text_prob`、`infer_ms`、`audio_infer_ms`、`text_infer_ms`、`queue_ms`、`user_text`、`model_version`）、`adaptive_tuned`、`inference_degraded`（WARN）
- `turn_discarded`（空文本 WARN）、`turn_committed`、`generation_cancelled`（WARN）
- `llm_timing`、`tts_request_sent`、`tts_first_audio`、`turn_summary`

## 设计文档与目录结构

- **Phase 2**：[全双工打断与仲裁闭环设计](./docs/phase2-barge-in-design.zh-CN.md)（[English](./docs/phase2-barge-in-design.md)）
- **Phase 3**：[架构演进路线图（P0 / P1 / P2）](./docs/phase3-roadmap.zh-CN.md)（[English](./docs/phase3-roadmap.md)）
- **Phase 4**：[声学+文本 Hybrid EOU 重校准与帕累托调优报告](./docs/phase4-eou-hybrid-calibration.zh-CN.md)（[English](./docs/phase4-eou-hybrid-calibration.md)）
- **Phase 6**：[紧凑双头多语言语义模型迭代方案（路线 A）](./docs/phase6-compact-eou-backchannel-plan.zh-CN.md)（[English](./docs/phase6-compact-eou-backchannel-plan.md)）

```text
README.md / README.zh-CN.md                         中英文项目文档
docs/                                               中英双语架构设计与演进路线图文档
cmd/{server,replay,calibrate,synthpause,llmprobe}   实时服务、离线回放与校准工具
config.example.json                                 JSON 分层配置模板
.env.example                                        Docker Compose 环境变量模板
docker-compose.yml / Dockerfile                     双容器编排（Go 服务 + Python 推理 Worker）
inference-worker/                                   Python HTTP/1.1 UDS Worker（多进程池 + ONNX + 单测）
scripts/                                            voxflow.sh、fetch_models.sh、fetch_eot_bench.py
web/                                                内嵌模块化 ES 浏览器客户端（app/waveform/transport/arch-graph/inspector/i18n/worklets）
internal/                                           clock audio vad state arbiter session pacer lang
                                                    provider telemetry telephony experiment replay
                                                    config live rtc ws chunker inference
eval/{schema,dataset,datasets,configs,scorers,calibrate,synth}
bench/                                              Tier-A 冒烟测试
.golangci.yml                                       golangci-lint v2（含 sloglint）规范
```
