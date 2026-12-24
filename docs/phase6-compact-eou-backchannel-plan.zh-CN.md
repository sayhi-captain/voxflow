# 路线 A：轻量多语言双头语义模型迭代方案（替代 0.5B 通用基座）

<p align="center">
  <a href="./phase6-compact-eou-backchannel-plan.md">English</a> | <strong>简体中文</strong>
</p>

> **状态**：**Slices 6.1–6.4（v2 轻量双头模型）已全部完成并接入线上 `.env`**（详细训练、诊断与基线对比见 [`phase6-dual-head-training-report.zh-CN.md`](./phase6-dual-head-training-report.zh-CN.md)）。  
> **目标**：在不损失 G1 / G2 / G2-CS / G2-ML 门禁准确度的前提下，用单一轻量多语言 Encoder 双头模型（实测 `93.45 MB` INT8 ONNX、CPU `P50=2.33–2.63 ms / P95=3.06–3.16 ms`）替代 `378 MB` 的 `Qwen2.5-0.5B` 文本 EOU 模型并原生承接语义 Backchannel 分类，大幅提升 CPU 并发并显著降低推理进程常驻内存。

## 1. 现状瓶颈与演进动机

当前 `inference-worker` 的 CPU 并发与内存瓶颈集中在语义 EOU 模型（`turn-detector-v0.4.1-intl`，基于 `Qwen2.5-0.5B` INT8 ONNX）：

| 维度 | 旧基线（0.5B Decoder + 规则 Backchannel） | Slice 6.1 门控优化（已上线） | 路线 A 实测（v2 Granite-97M 双头 Encoder，已接入 `.env`） |
| :--- | :--- | :--- | :--- |
| **模型磁盘体积** | `378 MB`（仅 Text EOU） | `378 MB` | **`93.45 MB`**（EOU + Backchannel 合一，**PASS `<= 100 MB`**） |
| **单 Worker 常驻内存** | `905.3 MB` 实测（评测峰值 `1079.8 MB`） | `905.3 MB` | **`577.0 MB`**（较旧基线 `-36.3%`；含 180K 词表 `291 MB`，词表裁剪可进一步降至 `<= 200 MB`） |
| **单次 CPU 推理延迟** | `P50=18.50 ms / P95=18.61 ms`（Apple M4 实测） | 跳过 `audio_prob <= 0.15` 与未定稿 partial（`skip_high=1.0` 保留语义否决） | **EOU `P50=2.33 ms / P95=3.06 ms`；BC `P50=2.63 ms / P95=3.16 ms`**（**PASS `<= 25 ms`**） |
| **语义 Backchannel 能力** | 零权重规则 + 可选逃生短语 | 双向灰色地带预过滤已就绪 | **共享前向原生产出语义概率**（`sid-bench en 94.7%` / `zh 87.1%`，`wait_interrupt 95.0%`） |
| **单 8C16G 节点并发目标** | 待生产节点压测（`make worker-load`） | 待生产节点压测（`make worker-load`） | 目标 **150–250+ 路**（单次延迟提速 6–8×，待 Linux 8C16G 节点 `make worker-load` 实测） |

## 2. 模型选型与双头架构设计

### 2.1 基座选型

- **已选定基座：`ibm-granite/granite-embedding-97m-multilingual-r2`**（Apache-2.0，97M 总参，180K 精简词表，覆盖 200+ 语种；已离线下载至 `models/hf-granite-97m-r2/`，实际导出 FP32 `372.02 MB`、INT8 **`93.45 MB`**，无需词表裁剪即通过 `<= 100 MB` 门禁）。
- **备选基座**：`jhu-clsp/mmBERT-small`（ModernBERT 多语言编码器，总参 `140M` = `42M` Transformer + `98M` 词表 Embedding；若要满足 `<= 100 MB` INT8 体积门禁，导出前需按目标语种进行词表裁剪）。
- **为什么不选超小 Decoder（如 135M）**：100M 级自回归 Decoder 在中文与多语言混说场景下泛化明显弱于双向多语言 Encoder，且分类任务天然更适合 Encoder 双向注意力。

### 2.2 双头多任务结构（Shared Backbone + Dual Heads）

在同一多语言 Encoder 的 `[CLS]` / Mean Pooling 表示之上挂载两个极轻量线性分类头：

1. **EOU Head（`eou_logit`）**：输入 `agent_text[-200:] [SEP] normalized_user_text`（截断 `128` tokens），输出话轮完结概率 `text_prob ∈ (0, 1)`，替代 `turn-detector-v0.4.1-intl`。
2. **Backchannel Head（`bc_logit`）**：输入 `agent_text[-120:] [SEP] raw_overlap_text`（截断 `64` tokens，保留问号/感叹号等语气标点），输出 `is_backchannel` 概率，替代独立挂载的 `ONNXBackchannelClassifier`。

### 2.3 与 `inference-worker` 的兼容接入契约

- 复用现有置信度短路门控（`INFER_TEXT_EOU_SKIP_LOW` / `INFER_TEXT_EOU_SKIP_HIGH` + `_has_trailing_digits` 保护）与 Backchannel 灰色地带预过滤，仅在模糊样本上调用轻量双头模型。
- 在 `inference-worker/server.py` 中新增统一加载器（`UNIFIED_SEMANTIC_MODEL_DIR`，自动探测多输出节点 `eou_logits` / `bc_logits`），同时保持与现有 `TEXT_EOU_MODEL_DIR` + `BACKCHANNEL_MODEL_DIR` 完全向后兼容。

## 3. 数据集规划（开源底座 70–80% + 自备补强 20–30%）

### 3.1 开源现成数据（构建通用多语言底座）

| 任务 | 推荐开源数据集 | 规模与特点 | 使用方式与注意事项 |
| :--- | :--- | :--- | :--- |
| **EOU 底座** | `pipecat-ai/smart-turn-data-v3.2-train` | 27.1 万条音频，覆盖 23 语种 | 提取转写与完结标签用于多语言语义对齐与验证 |
| **EOU 文本截断** | SpokenWOZ、MultiWOZ、DailyDialog、中文 LCCC | 几十万轮自然口语对话 | 按随机词边界构造“句中未完（0） vs 句尾完结（1）”样本，通过大模型 API 离线打标 |
| **Backchannel 底座** | Switchboard Backchannel 标注集（`phiresky/backchannel-prediction`） | 区分 `non-bc` / `dialog-bc` / `monologuing-bc` | 英文附和词与插话基础训练集 |
| **真实重叠对话** | CANDOR 语料库 | 1,656 段自然双人对话、850+ 小时、词级毫秒时间戳 | 提取真实叠声插话与短促附和片段 |
| **严格隔离测试集** | `livekit/eot-bench-data`（中英 2,088 条） | 真实人机对话评测集 | **严禁混入训练集**，仅保留用于最终 G1 校准门禁 |

### 3.2 必须自备的数据（决定生产体感上限）

1. **结构化口述句中停顿（合成数据，1–2 万条）**：覆盖手机号、验证码、订单号、邮箱、地址、银行卡号在中英及混说场景下的中途停顿（如 `"我的手机号是 138"`、`"my email is john at"`），混入阿拉伯数字与口语汉字/英文读法（`"42"` vs `"四十二"`）。
2. **线上真实 ASR 脏转写日志（2,000–5,000 条）**：从 Deepgram / Gladia 实际通话日志中脱敏抽样，保留同音错字、口吃重复、中英混说和无标点残缺句，重点沉淀误抢话与误打断难例。
3. **中文/混说短打断 vs 附和词对立样本（每类 2,000–3,000 条）**：补充开源数据稀缺的中文短词消歧（如附和 `"嗯嗯/对/好的/行/明白"` vs 短打断 `"不对/等等/停下/换一个/错了/先别说"`），结合 `agent_text` 上下文由 LLM 批量合成并人工抽检清洗。

## 4. 大模型 API 打标、微调与量化方案

1. **大模型 API 离线打标与软标签评分**：
   - 统一通过 **OpenAI 兼容大模型 API**（优先选用 Apache-2.0 / MIT 开源权重模型，如 Qwen2.5/Qwen3、DeepSeek）对 EOU 与 Backchannel 样本执行批量离线打标与难例合成：基于 `[agent_text, user_text]` 分类提示词，在接口支持 logprobs 时直接提取首 token（`Y`/`N` 或 `1`/`0`）概率得到连续软标签 $p_{\text{llm}}$，否则输出结构化 JSON 标签与置信度。
   - EOU 头采用 `α · KL(p_student || p_llm) + (1 - α) · BCE(y)`（硬标签场景采用校准 `BCE`）；Backchannel 头采用加权 `BCE`（提高真实打断召回权重，防止漏打断）。
2. **防偷懒预处理对齐**：
   - EOU 分支训练与推理严格执行 **NFKC 归一化 + 小写 + 剥离所有标点**，避免模型依赖 ASR 句号偷懒。
   - Backchannel 分支保留 `?`/`!` 等语气标点特征，但训练时随机以 30% 概率丢弃标点，确保无标点短打断也能靠语义准确识别。
3. **量化导出与校准**：
   - 采用词表 Embedding 行级 INT8 + Transformer 线性层 QAT（或静态校准）INT8 导出 ONNX（`model_q8.onnx` + `tokenizer.json` + `languages.json`）。
   - 在验证集上按语种重新拟合校准阈值（写入 `languages.json`），确保与 `fuse_eou_probs` 的概率尺度对齐。

## 5. 分阶段迭代里程碑与验收门禁

| 阶段 | 核心交付 | 实测验收结果 | 状态 |
| :--- | :--- | :--- | :--- |
| **Slice 6.1** | `HybridEOUPredictor` 置信度短路门控（`INFER_TEXT_EOU_SKIP_LOW/HIGH` + 尾随数字绕过）与 `ONNXBackchannelClassifier` 灰色地带预过滤 | 单元测试全通过；不改变 G1/G2 门禁达标结论 | **已完成** |
| **Slice 6.2** | 离线数据构建与大模型 API 软标签流水线（SwDA + RAMC + KdConv + CrossWOZ 共 43,386 条 + 5 类长尾合成 8,194 条 + `deepseek-v4.1-flash` 1,000 条高难软标签，907 条回填） | 产出 **51,580 条**均衡样本（`train=46,207 / val=5,373`），对 7,381 条留出基准索引 **0 泄漏** | **已完成** |
| **Slice 6.3** | 双头 `granite-embedding-97m-multilingual-r2`（v2：`context_drop_prob=0.35`、`label_smoothing=0.03`、Macro-F1 阈值校准）微调、INT8 ONNX 导出与 `UnifiedSemanticONNXAdapter` | INT8 体积 **`93.45 MB`**（PASS `<= 100 MB`）；2 线程 CPU P95 **`3.41 ms`**（PASS `<= 25 ms`）；孤立 RSS **`577.0 MB`**（较旧基线 `905.3 MB` 降 36.3%，进一步压到 `<= 200 MB` 需后续裁剪 180K 词表） | **已完成** |
| **Slice 6.4** | 4 基准 12,905 条全量评测、LiveKit `v0.4.1-intl` 同口径对比、线上 `.env`（`UNIFIED_SEMANTIC_MODEL_DIR=/models/unified-semantic`）接入与 `inference-worker` 实测验证 | `sid-bench en 94.7% / zh 87.1%`、`ten-turn wait_interrupt 95.0%`、`ten_eou 86.5%`、`swda_eou 80.4%`；Hybrid EOU 语义否决与上下文 BC 最小对线上实测通过；8C16G 并发压测待 Docker/Linux 环境复测 | **已完成（v2 已接入 `.env`）** |
