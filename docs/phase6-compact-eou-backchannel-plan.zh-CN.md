# 路线 A：轻量多语言双头语义模型迭代方案（替代 0.5B 通用基座）

<p align="center">
  <a href="./phase6-compact-eou-backchannel-plan.md">English</a> | <strong>简体中文</strong>
</p>

> **本地个人学习与 LiveKit 许可声明**：本项目**严格仅限本地个人学习与技术研究使用，不发布、不商用、不对外分发任何模型权重或蒸馏派生模型**。需明确 `livekit/turn-detector` 受 LiveKit Model License 约束（条款禁止在 LiveKit Agents 之外单独使用，并禁止使用其输出开发非 LiveKit 模型，且无个人/非商用例外）。因此 Slice 6.2 中任何涉及 LiveKit 教师软标签的实验均严格限于个人本地环境、**永不对外发布或分发**；如需对外发布或部署，必须关闭 LiveKit（`TEXT_EOU_MODEL_DIR=off`）并仅基于人工标注/宽松开源许可数据训练（或将 Phase 6 收缩为仅训练 Backchannel/打断分类头）。  
> **状态**：Slice 6.1（置信度短路门控与双向 ONNX Backchannel 灰色地带预过滤）**已完成**；Slice 6.2–6.4（数据管线、轻量编码器微调与 INT8 替换）已纳入 Phase 6 迭代路线。  
> **目标**：在不损失 G1 / G2 / G2-CS / G2-ML 门禁准确度的前提下，用单一轻量多语言 Encoder 双头模型（`< 100 MB` INT8 ONNX、CPU `8–20 ms`）替代 `378 MB` 的 `Qwen2.5-0.5B` 文本 EOU 模型并原生承接语义 Backchannel 分类，将单机 CPU 并发能力提升 **3–5 倍**、推理进程常驻内存降低 **70%+**。

## 1. 现状瓶颈与演进动机

当前 `inference-worker` 的 CPU 并发与内存瓶颈集中在语义 EOU 模型（`turn-detector-v0.4.1-intl`，基于 `Qwen2.5-0.5B` INT8 ONNX）：

| 维度 | 当前基线（0.5B Decoder + 规则 Backchannel） | Slice 6.1 门控优化（已上线） | 路线 A 目标（轻量双头 Encoder） |
| :--- | :--- | :--- | :--- |
| **模型磁盘体积** | `378 MB`（仅 Text EOU） | `378 MB` | **`40–100 MB`**（EOU + Backchannel 合一） |
| **单 Worker 常驻内存** | `600 MB–1.0 GB`（随 `INFER_WORKERS` 线性翻倍） | `600 MB–1.0 GB` | **`< 200 MB`** |
| **单次 CPU 推理延迟** | `80–150 ms`（普通云主机 x86 4 核） | 跳过 `audio_prob <= 0.15` 与未定稿 partial（重校准后 `skip_high=1.0`，高声学置信度停顿保留语义否决） | **`8–20 ms`**（P95 `<= 25 ms`） |
| **语义 Backchannel 能力** | 零权重规则 + 可选 `VOXFLOW_BARGE_ESCAPE_PHRASES` / `INFER_ESCAPE_PHRASES` | 双向灰色地带预过滤已就绪 | **共享前向原生产出语义概率**，无需加载第 4 个大模型 |
| **单 8C16G 节点并发目标** | 待实测基线（使用 `make worker-load` 压测） | 待实测基线（使用 `make worker-load` 压测） | **150–250+ 路**（通过 `bench/worker_load_test.go` 实测验收） |

## 2. 模型选型与双头架构设计

### 2.1 基座选型

- **首选基座：`ibm-granite/granite-embedding-97m-multilingual-r2`**（Apache-2.0，97M 总参，180K 精简词表，覆盖 200+ 语种，估算 INT8 约 `95 MB`——尚待实际导出验证，距 `100 MB` 门禁余量较紧，若超限则回退词表裁剪）。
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
| **EOU 文本截断** | SpokenWOZ、MultiWOZ、DailyDialog、中文 LCCC | 几十万轮自然口语对话 | 按随机词边界构造“句中未完（0） vs 句尾完结（1）”样本，经教师模型打软标签 |
| **Backchannel 底座** | Switchboard Backchannel 标注集（`phiresky/backchannel-prediction`） | 区分 `non-bc` / `dialog-bc` / `monologuing-bc` | 英文附和词与插话基础训练集 |
| **真实重叠对话** | CANDOR 语料库 | 1,656 段自然双人对话、850+ 小时、词级毫秒时间戳 | 提取真实叠声插话与短促附和片段 |
| **严格隔离测试集** | `livekit/eot-bench-data`（中英 2,088 条） | 真实人机对话评测集 | **严禁混入训练集**，仅保留用于最终 G1 校准门禁 |

### 3.2 必须自备的数据（决定生产体感上限）

1. **结构化口述句中停顿（合成数据，1–2 万条）**：覆盖手机号、验证码、订单号、邮箱、地址、银行卡号在中英及混说场景下的中途停顿（如 `"我的手机号是 138"`、`"my email is john at"`），混入阿拉伯数字与口语汉字/英文读法（`"42"` vs `"四十二"`）。
2. **线上真实 ASR 脏转写日志（2,000–5,000 条）**：从 Deepgram / Gladia 实际通话日志中脱敏抽样，保留同音错字、口吃重复、中英混说和无标点残缺句，重点沉淀误抢话与误打断难例。
3. **中文/混说短打断 vs 附和词对立样本（每类 2,000–3,000 条）**：补充开源数据稀缺的中文短词消歧（如附和 `"嗯嗯/对/好的/行/明白"` vs 短打断 `"不对/等等/停下/换一个/错了/先别说"`），结合 `agent_text` 上下文由 LLM 批量合成并人工抽检清洗。

## 4. 微调、蒸馏与量化方案

1. **教师软标签蒸馏（Knowledge Distillation）**：
   - 使用本地已有的 `livekit/turn-detector-v0.4.1-intl`（以及更强云端 LLM 辅助难例）对 EOU 训练集打出连续概率软标签 $p_{\text{teacher}}$。
   - EOU 头采用 `α · KL(p_student || p_teacher) + (1 - α) · BCE(y)` 联合损失；Backchannel 头采用加权 `BCE`（提高真实打断召回权重，防止漏打断）。
2. **防偷懒预处理对齐**：
   - EOU 分支训练与推理严格执行 **NFKC 归一化 + 小写 + 剥离所有标点**，避免模型依赖 ASR 句号偷懒。
   - Backchannel 分支保留 `?`/`!` 等语气标点特征，但训练时随机以 30% 概率丢弃标点，确保无标点短打断也能靠语义准确识别。
3. **量化导出与校准**：
   - 采用词表 Embedding 行级 INT8 + Transformer 线性层 QAT（或静态校准）INT8 导出 ONNX（`model_q8.onnx` + `tokenizer.json` + `languages.json`）。
   - 在验证集上按语种重新拟合校准阈值（写入 `languages.json`），确保与 `fuse_eou_probs` 的概率尺度对齐。

## 5. 分阶段迭代里程碑与验收门禁

| 阶段 | 核心交付 | 验收门禁 | 状态 |
| :--- | :--- | :--- | :--- |
| **Slice 6.1** | `HybridEOUPredictor` 置信度短路门控（`INFER_TEXT_EOU_SKIP_LOW/HIGH` + 尾随数字绕过）与 `ONNXBackchannelClassifier` 灰色地带预过滤 | 单元测试全通过；不改变 G1/G2 门禁达标结论 | **已完成** |
| **Slice 6.2** | 离线数据构建与教师软标签蒸馏流水线（开源数据清洗 + 结构化口述/中文短打断合成脚本） | 产出 10 万+ 脱敏平衡样本，零 `eot-bench` 泄露 | 待启动 |
| **Slice 6.3** | 双头 `granite-embedding-97m-multilingual-r2`（或词表裁剪版 `mmBERT-small`）微调、INT8 ONNX 导出与 `UNIFIED_SEMANTIC_MODEL_DIR` 统一双头适配器 | 模型体积 `<= 100 MB`；单核/4 核 CPU P95 `<= 25 ms`；单 Worker RSS `<= 200 MB` | 待启动 |
| **Slice 6.4** | 全量虚拟时钟门禁与真实 worker 并发压测验收（`bench/worker_load_test.go` / `make worker-load`） | **G1**（PIR 相对降幅 `>= 50%`，Gap P50 增量 `<= +100 ms`）、**G2 / G2-CS / G2-ML** 全通过，单机 8C16G 稳态并发 `>= 150 路`（实测 RSS 与 P95） | 待启动 |
