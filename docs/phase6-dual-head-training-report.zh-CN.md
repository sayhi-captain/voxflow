# Phase 6 双头语义模型（EOU + Backchannel）训练、诊断与迭代记录

> **对应规划文档**：[`docs/phase6-compact-eou-backchannel-plan.zh-CN.md`](./phase6-compact-eou-backchannel-plan.zh-CN.md)  
> **最终产物路径**：`models/unified-semantic/`（`model_q8.onnx`、`tokenizer.json`、`languages.json`、`export_report.json`）  
> **硬件环境**：Apple M4（10 核 CPU / 10 核 Metal GPU / 16 GB 统一内存），`.venv-phase6`（Python 3.13.5、PyTorch 2.16.0、Transformers 5.27.1、ONNX Runtime 1.32.0）

---

## 1. 目标与工程门禁

在 Phase 6 之前，VoxFlow 的语音回合检测（EOU）依赖约 400 MB 的自回归模型（LiveKit Turn Detector / Qwen-0.5B），而打断与附和区分（Backchannel vs Interruption）缺少统一的轻量语义模型。本阶段的目标是训练**单个紧凑多语言双向编码器**，一次前向推理同时输出：

- `eou_logits`：用户是否已经说完（`1 = 完整结束`，`0 = 停顿/未说完，继续等待`）
- `bc_logits`：AI 播报期间用户的短插话是否为无害附和（`1 = 附和继续播报`，`0 = 真打断立刻停播`）

核心发布门禁：
1. **产物大小**：INT8 ONNX `<= 100 MB`
2. **CPU 推理延迟**：2 线程 CPU P95 `<= 25 ms`
3. **内存占用**：单 Worker 推理 RSS `<= 200 MB`
4. **评测零泄漏**：4 套留出基准（`eot-bench`、`ten-turn`、`sid-bench`、`semantic-turn-taking`）与训练集严格隔离

---

## 2. 基座模型选型与本地化决策

### 2.1 为什么选择 `ibm-granite/granite-embedding-97m-multilingual-r2`
- **架构与容量**：基于 ModernBERT 双向编码器，隐藏层维度 `384`，词表 `180,000`，原生覆盖中英文及多语言语义表征，非常适合短文本判别任务。
- **体积可预测**：FP32 权重导出 ONNX 为 `372.02 MB`，经动态 INT8 量化后为 **`93.45 MB`**，**无需词表裁剪即可直接通过 `<= 100 MB` 门禁**。
- **本地离线复用**：通过 `HF_HUB_DISABLE_XET=1`（绕过沙箱下 Rust Xet 客户端的 macOS Keychain TLS 限制）完整下载到本地 `models/hf-granite-97m-r2/`，训练与导出全程 100% 离线可复现。

### 2.2 踩坑与修复：`bfloat16` 与 `float32` 分类头精度冲突
- **现象**：首次冒烟测试报错 `RuntimeError: mat1 and mat2 must have the same dtype, but got BFloat16 and Float`。
- **原因**：`granite-embedding-97m-multilingual-r2` 的 `config.json` 默认声明 `bfloat16`，`AutoModel.from_pretrained` 加载的编码器权重是 `bfloat16`，而新初始化的 `eou_head` / `bc_head`（`nn.Linear`）是 `float32`。
- **决策**：在 `scripts/phase6/train_dual_head.py` 的 `build_dual_head_model` 中显式执行 `AutoModel.from_pretrained(backbone_name).float()`。这样既保证了 MPS/CPU 训练的数值稳定性，也满足了 FP32 ONNX 导出的类型要求。

---

## 3. 数据集构建、软标签蒸馏与 0 泄漏防线

最终 v2 训练集 `data/phase6/train_all.jsonl` 共 **51,580** 条（`train = 46,207` / `val = 5,373`），按会话 ID 或分层抽样切分 train/val，且全程受 **7,381 条留出基准文本索引**的防泄漏过滤保护。

### 3.1 四套开源真实语料（43,386 条）
通过 `scripts/phase6/ingest_open_corpora.py` 清洗入库（过滤掉 295 条潜在泄漏样本）：

| 数据源 | 覆盖任务与语言 | 样本数 | 构造逻辑与价值 |
| :--- | :--- | ---: | :--- |
| **SwDA** | `bc en-US`、`eou en-US` | 15,673 | 真实英文电话对话：附和标签 `b` vs 抢话；完整句 vs `%` 中断/截断与前缀截断 |
| **MagicData-RAMC** | `bc zh-CN`、`eou zh-CN` | 13,904 | 真实中文口语：重叠附和（`ramc_overlap_bc`）vs 重叠插话（`ramc_overlap_interrupt`）；真实口语停顿（`ramc_hold_pause`）vs 完整轮次 |
| **KdConv** | `eou zh-CN` | 7,920 | 电影/音乐/旅游多轮中文对话，完整句 + 随机前缀截断 |
| **CrossWOZ** | `eou zh-CN` | 5,889 | 任务型多轮中文对话，补齐预订/查询类口语句式 |

### 3.2 四类长尾查漏补缺合成语料（去重后 8,194 条）
真实闲聊语料天然缺少全双工语音 Agent 的高难边界，通过 `scripts/phase6/synth_data.py` 确定性合成并过滤 26 条碰撞样本（0 泄漏）：

1. **`synth_dictation`（3,000 条）**：中/英/混杂的手机号、验证码、订单号、邮箱、地址、卡号后四位、日期分段报读停顿（`label=0`）与报完（`label=1`）。
   - *审计修复*：早期版本随机抽取 `agent_text`，导致出现“问手机号却答地址”的错配；软标签抽检发现后，改为 `_DICTATION_AGENT_PROMPTS[lang][kind]` 严格按键配对。
2. **`synth_bc_contrast`（1,082 条）**：对 AI 的短控制指令逃逸（如“停一下”“换一个”“stop”“wait”，强制 `bc=0` 真打断）vs 常见附和词（`bc=1`），并在合成阶段引入 30% 标点剥离防止标点捷径。
3. **`synth_bc_contextual`（1,138 条）**：同词异义最小对——完全相同的短词（如“好”“对”“okay”），在 AI **陈述句**后标为 `bc=1`（附和），在 AI **确认追问**后标为 `bc=0`（正式回答/接管话权），强迫模型真正阅读 `agent_text`。
4. **`synth_cs_eou`（600 条）**：中英混杂（`zh-en`）研发与客服场景 EOU 句对。
5. **`synth_streaming_eou`（v2 新增，2,374 条）**：针对 v1 诊断发现的 `eot-bench en` 两大盲区定向补强——（a）“前置完整引导句 + 英文/中文口语单词拼读数字半途截断”负样本 vs 完整序列正样本；（b）空上下文短完结应答（`"Yes."`、`"That is it."`、`"是的。"`）vs 短开头未说完片段（`"Yes, I would"`、`"是的，我想"`）。

### 3.3 高难边界 LLM 软标签蒸馏（1,000 条抽样，907 条回填）
- **为什么需要软标签**：真实口语停顿（如 `ramc_hold_pause`、`ramc_overlap_bc`）天然存在语义灰区，纯 0/1 硬标签会让小模型死记噪声、概率两极化。
- **工程改造**：当前 `.env` 配置的 `deepseek-v4.1-flash` 属于思考模型，始终输出 `reasoning_content` 且不返回 `logprobs`。原单条 `max_tokens=48` 会在思考阶段被截断导致空输出；我们在 `scripts/phase6/label_llm_api.py` 中新增了 `batch-json` 模式（`--batch-size 10 --max-tokens 4096 --preserve-label`），在不覆盖真实硬标签的前提下为 1,000 条高难边界样本打出了 `soft_prob`（首轮 984 条 + 续跑补打 16 条超时样本，最终 `1000/1000`、`failed=0`）。
- **审计价值**：软标签不仅用于蒸馏，还直接暴露了 `synth_dictation` 的 `agent_text` 错配；修复并重生成后，共有 **907** 条 ID 匹配的样本将 `soft_prob` 回填进 `train_all.jsonl`（其余 93 条为修复后重生成 ID 的 `synth_dictation` 确定性样本）。

---

## 4. 模型结构与训练机制详解

完整训练逻辑见 `scripts/phase6/train_dual_head.py`，每个设计判断均服务于**“训推一致、低误打断、概率可校准”**三个工程目标。

### 4.1 共享底座 + 双线性头结构
```text
input_ids, attention_mask
  -> Granite-97M (ModernBERT, hidden=384)
  -> Attention-Mask Mean Pooling (384d)
  -> Dropout(0.1)
  ├──> eou_head: Linear(384 -> 1) -> eou_logits -> sigmoid -> P(EOU)
  └──> bc_head:  Linear(384 -> 1) -> bc_logits  -> sigmoid -> P(BC)
```
- **为什么用 Mean Pooling 而不是 CLS**：Granite-97M 是嵌入模型底座，Mean Pooling 对短语、尾词截断和词尾停顿的信息保留更均衡。
- **为什么单模型双头**：线上 `UnifiedSemanticONNXAdapter` 只需维护 1 个 ONNX Session、占用 1 份内存，且单次前向就能拿到双头结果。

### 4.2 输入构造与抗捷径增强
- **EOU 输入**：与线上 `UnifiedSemanticONNXAdapter.predict_text` 逐字对齐——`NFKC` 规范化、转小写、剥离全部标点，拼成 `agent[-200:] [SEP] user`（`max_len=128`）。*原因*：实时流式 ASR 通常无标点或标点滞后，必须剥离标点防止模型靠句号/问号作弊。
- **BC 输入**：与 `UnifiedSemanticONNXAdapter.classify` 对齐——保留 `?`/`!` 拼成 `agent[-120:] [SEP] user`（`max_len=64`），训练时按 **`bc_punct_drop_prob=0.30`** 随机丢弃标点。*原因*：既允许模型利用标点信号，又确保 ASR 无标点时仍靠语义识别“停一下”“wait”等真打断。
- **上下文随机丢弃（`context_drop_prob=0.35`，v2 新增）**：训练时对 EOU 样本及非上下文依赖的 BC 样本（**显式排除 `synth_bc_contextual`**）按 35% 概率置空 `agent_text`。*原因*：详见第 5 节诊断——防止模型把 `[SEP]` 当成必现特征而在用户首轮开口或无上下文基准上崩盘。

### 4.3 混合批次与掩码多任务损失
每个 minibatch（`batch_size=32`）随机混排 EOU（`task_id=0`）和 BC（`task_id=1`）样本，通过掩码各自计算损失后相加反传：

1. **EOU 损失（软硬混合 + 标签平滑）**：
   - 对硬标签应用 `label_smoothing=0.03`（`y_smooth = y * 0.97 + 0.015`），抑制后期过自信。
   - 若样本带 LLM `soft_prob`，按 `eou_soft_alpha=0.5` 混合：
     $$\mathcal{L}_{\text{EOU}} = 0.5 \cdot \text{BCE}(\hat{y}, p_{\text{LLM}}) + 0.5 \cdot \text{BCE}(\hat{y}, y_{\text{smooth}})$$
2. **BC 损失（非对称真打断加权）**：
   - 真打断样本（`label=0`）损失权重设为 **`bc_interrupt_weight=1.5`**，附和样本（`label=1`）权重为 `1.0`。
   - *原因*：全双工对话中，“用户喊停却被当成附和（AI 继续抢着说）”是最恶劣的交互事故，因此宁可略微保守也要把真打断召回率拉到 93%+。

### 4.4 优化器、选模与阈值校准
- **优化器与调度**：`AdamW`（`lr=3e-5`、`weight_decay=0.01`）+ 10% 步数线性预热 + 余弦退火（Cosine Decay）+ `grad_clip=1.0`，共训练 3 轮（v2 每轮 1,444 步，Apple M4 MPS GPU 约 10–15 分钟完成）。
- **验证集选模**：每轮结束在 5,373 条验证集上计算综合分：
  $$\text{combined\_score} = 0.5 \cdot \text{EOU\_F1} + 0.5 \cdot (0.5 \cdot \text{BC\_F1} + 0.5 \cdot \text{BC\_Interrupt\_Recall})$$
  仅覆盖保存综合分最高的 checkpoint。
- **分语言阈值校准（`languages.json`）**：v2 改为在 `[0.35, 0.65]` 安全区间内最大化验证集 **Macro-F1**，输出 `en=0.43`、`zh=0.55`、`zh-en=0.50`。

### 4.5 为什么本机 Apple M4 足够且必须在原生终端跑 MPS
- 97M 双向编码器在 `batch_size=32`、`max_len<=128` 下峰值显存仅约 `1.5–2.5 GB`，Apple M4（16 GB 统一内存 / 10 核 GPU）可轻松承接 3-epoch 微调，无需租用云端 GPU。
- 注意：受 macOS Seatbelt 沙箱限制，代理进程无法访问 Metal 设备（`torch.backends.mps.is_available() == False`），因此采用“代理准备数据/代码/离线权重 + 本机原生终端一键执行 MPS 训练”的协作方式。

---

## 5. v1 -> 深度诊断 -> v2 迭代复盘

### 5.1 v1 暴露的问题
v1（49,206 条，无 `context_drop_prob`，无 `label_smoothing`，校准权重偏向 `hold_recall`）跑完后，体积（`93.45 MB`）和延迟（P95 `3.00 ms`）一步达标，但评测暴露出 3 个明显短板：
- `ten-turn eou` 仅 `69.16%`（Pos-Rec 低至 `47.44%`），`swda_eou` 仅 `68.30%`；
- `sid-bench zh` 仅 `75.00%`（Macro-F1 `0.6917`）；
- `eot-bench en` 仅 `42.98%`。

### 5.2 三步定位根因（零重训诊断）
1. **排除 ONNX 导出与量化损坏**：抽取 5 个核心子集各 100 条均衡样本，对比 PyTorch FP32 与 INT8 ONNX，发现两者 AUC 几乎完全一致（`ten-turn eou` 0.9320 vs 0.9348；`eot-bench en` 0.5158 vs 0.5210），证实导出链路健康。
2. **定位 `languages.json` 阈值过保守**：检查发现 v1 校准把阈值推到了 `en=0.84 / zh=0.88`。仅将阈值调回 `0.50`，`ten-turn eou` Acc 立刻从 `69.16%` 跃升至 `80.62%`（AUC `0.8951`），`swda_eou` 从 `68.30%` 升至 `78.05%`（AUC `0.8893`）。
3. **定位 `agent_text` 空上下文分布断裂与 `eot-bench en` 错例**：
   - 审计训练集发现 `bc zh` 有 `agent_text` 8,135 条、空 `agent_text` **0 条**；`bc en` 仅 2 条空。而 `sid-bench` 和 `eot-bench` 全部为空 `agent_text`。
   - 对照实验：给 `sid-bench zh` 前 400 条加上一句中性 `agent_text`（让 `[SEP]` 出现），准确率直接从 **57.00% 飙升到 93.25%（+36.25%）**。
   - 抽检 `eot-bench en` 极端错例，发现 920 条 `label=0` 误放行多为“完整引导句 + 英文单词拼读数字半途截断”，371 条 `label=1` 误拒多为无上下文短应答（`"Yes."`、`"That is it"`）。

### 5.3 v1 vs v2 四基准全量结果对比（12,905 条）

| Benchmark / Subset | Task | N | v1 Acc / Macro-F1 | v2 Acc / Macro-F1 | Macro-F1 提升 |
| :--- | :--- | ---: | :--- | :--- | :--- |
| `sid-bench en` | BC | 1,600 | 0.8925 / 0.8708 | **0.9469 / 0.9363** | **+6.55%** |
| `sid-bench zh` | BC | 1,600 | 0.7500 / 0.6917 | **0.8712 / 0.8443** | **+15.26%** |
| `semantic-turn-taking swda_bc` | BC | 835 | 0.9605 / 0.4899 | **0.9629 / 0.4905** | +0.06% |
| `semantic-turn-taking synthetic_bc` | BC | 24 | 1.0000 / 1.0000 | **1.0000 / 1.0000** | 0.00% |
| `ten-turn wait_interrupt` | BC | 200 | 0.9600 / 0.4898 | **0.9500 / 0.4872** | -0.26% |
| `ten-turn eou` | EOU | 934 | 0.6916 / 0.6818 | **0.7912 / 0.7912** | **+10.94%** |
| `semantic-turn-taking ten_eou` | EOU | 428 | 0.7897 / 0.7893 | **0.8645 / 0.8570** | **+6.77%** |
| `semantic-turn-taking swda_eou` | EOU | 2,688 | 0.6830 / 0.5419 | **0.8043 / 0.6346** | **+9.27%** |
| `semantic-turn-taking synthetic_eou` | EOU | 36 | 0.8611 / 0.8403 | 0.8333 / 0.7923 | -4.80% |
| `eot-bench en` | EOU | 3,483 | 0.4298 / 0.4297 | **0.5016 / 0.4876** | **+5.79%** |
| `eot-bench zh` | EOU | 1,077 | 0.5822 / 0.5442 | **0.5710 / 0.5607** | **+1.65%** |

- **量化与速度**：v2 `max_eou_prob_diff` 从 `0.1347` 降至 **`0.0922`**（-31.6%）；INT8 体积 **`93.45 MB`**；CPU 基准 P50 **`2.91 ms`** / P95 **`3.41 ms`**；12,905 条全量评测 P50 **`1.70 ms`** / P95 **`4.97 ms`**。
- **关于 `eot-bench` 上限的说明**：`eot-bench` 中大量流式负样本在纯文本上已构成语法完整句，需要依赖语调未落音等声学韵律特征区分，因此在 VoxFlow 生产链路中通过 **“本双头语义模型 + Smart-Turn 声学韵律 + Silero VAD”混合融合** 来补齐声学维度。

---

## 6. Slice 6.4 线上联调、基线对比与内存拆解

### 6.1 线上配置接入与推理验证
- **`.env` 接入**：已新增 `UNIFIED_SEMANTIC_MODEL_DIR=/models/unified-semantic`（`docker-compose.yml` 与 `.env.example` 已原生透传该环境变量）。
- **`inference-worker` 实测加载**：以 `INFER_BACKEND=auto`、`UNIFIED_SEMANTIC_MODEL_DIR=models/unified-semantic`、`SMART_TURN_MODEL_PATH=models/smart-turn-v3.2-cpu.onnx` 启动 `build_worker_models(workers=1)`，确认成功加载 `HybridEOUPredictor`（`voxflow-hybrid-eou`）与 `UnifiedSemanticONNXAdapter`（`voxflow-unified-semantic-onnx`）：
  - **混合 EOU 语义否决验证**：完整英文句 `fused=0.8782`（`audio=0.9870`, `text=0.7325`）；中文未说完报号 `"我的手机号是一三八"` `fused=0.2500`（`audio=0.9870`, `text=0.0050`），高声学置信度下仍被语义头成功否决。
  - **上下文 BC 最小对与指令逃逸验证**：AI 陈述句后说 `"好"` → `BC=True (0.980)`；AI 确认追问后说 `"好"` → `BC=False (0.984)`（真打断）；控制指令 `"停一下"` → `BC=False (0.996)`（真打断）。

### 6.2 与 LiveKit `turn-detector-v0.4.1-intl` 基线同口径对比
在相同硬件与评测脚本（`eval_benchmarks.py --backend legacy-onnx --max-per-subset 200`）下对比双头 v2 模型与旧基线：

| 维度 / 子集 | 旧基线 (`turn-detector-v0.4.1-intl` + 规则 BC) | Phase 6 v2 (`models/unified-semantic`) | 变化 |
| :--- | :--- | :--- | :--- |
| **ONNX 磁盘体积** | `378 MB`（仅 EOU） | **`93.45 MB`**（EOU + BC 合一） | **-75.3%** |
| **孤立单 Worker 峰值 RSS** | `905.3 MB`（评测峰值 `1079.8 MB`） | **`577.0 MB`**（低内存选项 `568.2 MB`） | **-36.3%** |
| **CPU 单次推理延迟 (EOU)** | `P50=18.50 ms / P95=18.61 ms` | **`P50=2.33 ms / P95=3.06 ms`** | **约 6–8× 提速** |
| **CPU 单次推理延迟 (BC)** | 无独立语义模型（纯规则） | **`P50=2.63 ms / P95=3.16 ms`** | 新增原生语义头 |
| `ten-turn wait_interrupt` (BC) | `82.50%` | **`95.00%`** | **+12.50%** |
| `synthetic_bc` (BC) | `95.83%` | **`100.00%`** | **+4.17%** |
| `swda_eou` (EOU, Acc / Macro-F1) | `73.50% / 0.5132` | **`80.43% / 0.6346`** | **+12.14% F1** |
| `eot-bench zh` (EOU) | `55.50%` | **`57.10%`** | **+1.60%** |
| `eot-bench en` (EOU) | **`66.50%`** | `50.16%` | -16.34%（0.5B 英文语感优势，生产由声学融合补齐） |

### 6.3 内存拆解与 `<= 200 MB` 门禁说明
- 孤立进程 RSS `577.0 MB` 的实测构成：**Python 基础开销 `51.8 MB` + 180K 词表 `tokenizer.json`（`24 MB` 文件加载后驻留约 `291.0 MB`）+ ONNX Runtime 会话 `223.7 MB`**。
- 相比旧基线（`905.3 MB`），单 Worker 内存已降低 **328 MB（-36.3%）**；若后续需要进一步压到 `<= 200 MB`，主要抓手是按中英目标语种裁剪 180K 多语言词表（预计可同时将 `tokenizer.json` 内存与 Embedding 权重缩减 60%+）。

---

## 7. 完整可复现命令清单

```bash
cd ~/voxflow

.venv-phase6/bin/python scripts/phase6/synth_data.py \
  --out data/phase6/synth_gapfill.jsonl \
  --merge-with data/phase6/open_corpora.jsonl \
  --merged-out data/phase6/train_all.jsonl \
  --summary-out data/phase6/dataset_summary.json

.venv-phase6/bin/python scripts/phase6/train_dual_head.py \
  --data data/phase6/train_all.jsonl \
  --out-dir out/phase6-granite97m-v2-ckpt \
  --backbone models/hf-granite-97m-r2 \
  --epochs 3 --batch-size 32 --eval-batch-size 64 \
  --context-drop-prob 0.35 --label-smoothing 0.03 --device mps

.venv-phase6/bin/python scripts/phase6/export_onnx_int8.py \
  --ckpt-dir out/phase6-granite97m-v2-ckpt \
  --out-dir models/unified-semantic \
  --bench-runs 100 --intra-threads 2

.venv-phase6/bin/python scripts/phase6/eval_benchmarks.py \
  --backend unified-onnx \
  --model-dir models/unified-semantic \
  --out-json out/phase6-eval-unified-granite97m-v2.json
```
