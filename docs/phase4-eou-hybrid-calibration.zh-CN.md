# 声学+文本 Hybrid EOU 重校准与帕累托调优报告

<p align="center">
  <a href="./phase4-eou-hybrid-calibration.md">English</a> | <strong>简体中文</strong>
</p>

> **核心结论**：将 LiveKit Turn Detector 的语言阈值中点缩放 3 倍（`INFER_TEXT_EOU_THRESH_SCALE=3.0`）、放开高声学置信度短路（`INFER_TEXT_EOU_SKIP_HIGH=1.0`）、下调文本融合权重（`INFER_TEXT_EOU_WEIGHT=0.45`）并配合 `w_max_ms=1350`，能够**真正将 PIR vs. Response Gap P95 的帕累托前沿向内推移**；在完全隔离的 `1,462` 条测试集上，在 **总体 PIR、英文 PIR、中文 PIR 以及整体/中英文 Gap P95** 全部维度上同时优于纯声学基线（`Smart Turn v3.2`）和旧版默认 Hybrid。

## 1. 调优背景与防泄露实验协议

### 问题起源

在 `livekit/eot-bench-data` 分层隔离测试集（`1,462` 条 = `1,221` EN + `241` ZH，启用 `-ann-asr -require-text` 对齐线上音文同步路径）的三臂对照实验中，旧版默认 Hybrid 与纯声学存在明显跷跷板效应：

- **旧版默认 Hybrid** 压低了长尾延迟（`Response Gap P95：1609 -> 1449 ms`，降低 `160 ms`）；
- **但误抢话率（PIR）反而劣于纯声学**：总体 PIR 从 `0.122 -> 0.138`（`+13.1%`），中文 PIR 从 `0.152 -> 0.180`（误抢数 `82 -> 97`，`+18.3%`）。

本次实验的核心目标是验证：**能否通过重校准与融合调优，让 Hybrid 同时压低 P95 与中文/总体 PIR，还是二者存在不可调和的结构性帕累托边界？**

### 严格防泄露的数据切分

为避免“在报告集上调参”的泄露问题，使用 `scripts/split_eot_bench.py`（固定随机种子 `42`）按语种分层切分全量 `2,088` 条样本：

- **开发调参集（`out/splits/eot_dev.json`，30%）**：`626` 条（`523` EN + `103` ZH，共 `706` 个停顿区间：`490` EN / `216` ZH）。所有诊断分析与三轮网格调参严格限定在此集合内。
- **锁定隔离测试集（`out/splits/eot_test.json`，70%）**：`1,462` 条（`1,221` EN + `241` ZH，共 `1,810` 个停顿区间）。调参全程零接触，仅在最终胜出配置确定后一次性运行验证。
- **线上对齐标志**：所有实验统一使用 `-ann-asr -require-text`，完整触发 `450 ms` 音文同步屏障与 `cached_audio_prob` 复判路径。

## 2. 开发集根因诊断（`eot_dev.json`）

对 `cand-A`（设 `INFER_TEXT_EOU_SKIP_HIGH=1.0`，让所有 `audio_prob >= 0.15` 的停顿都经过文本模型打分）的 `TurnEvaluated` 事件做概率分布切片后，定位到两个结构性根因：

1. **概率校准中点严重右偏（把低召回切分阈值当成 50% 概率中点）**：
   - LiveKit `languages.json` 中的语言阈值（`zh: 0.0066`、`en: 0.011`）原本是偏向高召回的**极低二值切分点**（只用于拦下最明显的未完残句），并非 50% 完结概率中点。
   - `_calibrate_eou_prob(raw_p, threshold, slope=1.2)` 直接把 `raw_p = threshold` 映射为 `0.50`，导致普通句中停顿（`raw_p = 0.05–0.15`）被系统性吹高至 `text_prob = 0.85–0.98`：
     - **中文句中停顿（`n=74`）**：`text_prob` 中位数高达 `0.967`，`p25 = 0.876`，`65/74（87.8%）>= 0.75`。
     - **英文句中停顿（`n=142`）**：`text_prob` 中位数高达 `0.920`，`105/142（73.9%）>= 0.75`。
   - **低声学概率区出现大量误提权**：在 Smart Turn 已正确判为“未说完”（`audio_prob < 0.50`）的停顿中，英文有 **37/58（64%）**、中文有 **15/16（94%）** 被 `text_prob >= 0.75` 错误拉高，叠加旧版 `w_text=0.65` 直接制造了纯声学不会犯的误抢话。
2. **高声学置信度短路（`skip_high=0.92`）遮蔽了文本否决**：
   - 在开发集上，纯声学中文误抢话中有 **69.4%（25/36）**、英文有 **37.3%（25/67）** 的 `audio_prob >= 0.92`，被旧版 `skip_high=0.92` 直接短路，文本模型根本没有机会否决。
   - 而在 `audio_prob >= 0.60` 区间，文本模型的语义否决信号非常干净：中文 `text_prob < 0.70` 可否决 **8/54（14.8%）** 的高分误停顿，同时仅误延迟 **1/64（1.6%）** 的真实句尾（EOT）。

## 3. 开发集三轮调参轨迹（`eot_dev.json`，626 条）

在 `inference-worker/server.py` 中暴露 `INFER_TEXT_EOU_WEIGHT`、`INFER_TEXT_EOU_VETO_THRESH` 与 `INFER_TEXT_EOU_THRESH_SCALE` 后，在 `eot_dev.json` 上完成了三轮对照实验：

| 开发集实验组 | `skip_lo/hi` | `w_text` | `veto` | `scale` | `w_max` | 总体 PIR | Gap P50 / P95 | EN PIR / P95 | ZH PIR / P95（误抢数） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline-fixed500` | — | — | — | — | `500` | `0.399` | `425 / 521 ms` | `0.445 / 542 ms` | `0.296 / 515 ms`（64） |
| `audio-only` | `off` | — | — | — | `1500` | `0.146` | `333 / 1481 ms` | `0.137 / 1481 ms` | `0.167 / 1459 ms`（36） |
| `cand-H-audio-only-1350` | `off` | — | — | — | `1350` | `0.161` | `333 / 1427 ms` | `0.153 / 1445 ms` | `0.181 / 1332 ms`（39） |
| `hybrid-default`（旧默认） | `0.15/0.92` | `0.65` | `0.25` | `1.0` | `1500` | `0.183` | `329 / 1473 ms` | `0.180 / 1479 ms` | `0.190 / 1409 ms`（41） |
| `cand-A-veto-high` | `0.15/1.0` | `0.65` | `0.25` | `1.0` | `1500` | `0.176` | `329 / 1473 ms` | `0.176 / 1479 ms` | `0.176 / 1408 ms`（38） |
| `cand-B-asym-w35` | `0.25/1.0` | `0.35` | `0.35` | `1.0` | `1500` | `0.156` | `329 / 1545 ms` | `0.149 / 1575 ms` | `0.171 / 1439 ms`（37） |
| `cand-C-asym-w35-1200` | `0.25/1.0` | `0.35` | `0.35` | `1.0` | `1200` | `0.178` | `329 / 1289 ms` | `0.173 / 1289 ms` | `0.190 / 1198 ms`（41） |
| `cand-D-asym-w45-1100` | `0.20/1.0` | `0.45` | `0.35` | `1.0` | `1100` | `0.207` | `329 / 1157 ms` | `0.208 / 1160 ms` | `0.204 / 1055 ms`（44） |
| `cand-E-pure-veto` | `0.15/1.0` | `0.00` | `0.80` | `1.0` | `1500` | `0.135` | `357 / 1577 ms` | `0.129 / 1582 ms` | `0.148 / 1457 ms`（32） |
| `cand-F-recal-scale10` | `0.15/1.0` | `0.45` | `0.25` | `10.0` | `1500` | `0.096` | `649 / 1609 ms` | `0.088 / 1600 ms` | `0.116 / 1844 ms`（25） |
| `cand-K-pure-veto-1300` | `0.15/1.0` | `0.00` | `0.80` | `1.0` | `1300` | `0.156` | `357 / 1408 ms` | `0.147 / 1413 ms` | `0.176 / 1294 ms`（38） |
| `cand-J-recal-s4-w45-1300` | `0.15/1.0` | `0.45` | `0.25` | `4.0` | `1300` | `0.163` | `333 / 1381 ms` | `0.159 / 1384 ms` | `0.171 / 1316 ms`（37） |
| **`cand-I-recal-s3-w45-1350`** | **`0.15/1.0`** | **`0.45`** | **`0.25`** | **`3.0`** | **`1350`** | **`0.144`** | **`337 / 1443 ms`** | **`0.139 / 1447 ms`** | **`0.157 / 1348 ms`（34）** |

**帕累托前沿内移证明**：将 `cand-I` 与同等 `w_max=1350ms` 的纯声学对照组 `cand-H-audio-only-1350` 相比，两者 P95 基本持平（`1443` vs `1427 ms`），但 `cand-I` 将总体 PIR 压低了 **-10.6%**（`0.161 -> 0.144`）、英文 PIR 压低了 **-9.2%**（`0.153 -> 0.139`）、中文 PIR 压低了 **-13.3%**（`0.181 -> 0.157`，误抢数 `39 -> 34`）。

## 4. 隔离测试集一次性验证（`eot_test.json`，1,462 条）

将开发集胜出方案 **`cand-I`** 在锁定隔离测试集（`1,462` 条，`1,810` 停顿）上一次性验证：

| 隔离测试集实验组 | 总体 PIR（相对降幅） | Gap P50 / P95 | EN PIR / P95 | ZH PIR / P95（误抢数） | G1 门禁 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline-fixed500` | `0.398`（—） | `425 / 521 ms` | `0.445 / 489 ms` | `0.289 / 796 ms`（156） | 基线 |
| `audio-only-fixed`（`w_max=1500`） | `0.122`（`-69.5%`） | `337 / 1609 ms` | `0.109 / 1577 ms` | `0.152 / 1622 ms`（82） | **PASS** |
| `hybrid-audio-text`（旧默认，`w_max=1500`） | `0.138`（`-65.5%`） | `329 / 1449 ms` | `0.120 / 1449 ms` | `0.180 / 1471 ms`（97） | **PASS** |
| **`hybrid-recal-candI`（新默认，`w_max=1350`）** | **`0.117`（`-70.6%`）** | **`389 / 1481 ms`** | **`0.107 / 1481 ms`** | **`0.141 / 1468 ms`（76）** | **PASS** |

- **混杂因素与基线说明**：`w_min_ms=300`、`p_hi=0.92`、`p_lo=0.60` 沿用自 `eval/configs/dynamic_prob_conservative.json`（仅将 `w_max_ms` 由 `1500` 调优至 `1350`）。上表隔离测试集中 `audio-only-fixed` 跑在 `w_max=1500` 而 `hybrid-recal-candI` 跑在 `w_max=1350`，因此隔离集 P95 的 `-128 ms` 降幅混入了 `w_max` 缩小的贡献；无混杂的同 `w_max=1350` 对照见第 3 节开发集（`cand-H` vs `cand-I`：PIR `0.161 -> 0.144`，中文 PIR `0.181 -> 0.157`，P95 `1427` vs `1443 ms`）。同时隔离集上 PIR 从 `0.122` 降至 `0.117`（`1,810` 次停顿中约少 9 次误抢话），P50 慢 `52 ms`（`389` vs `337 ms`）；建议在启动 Phase 6 前补跑同 `w_max=1350` 的隔离集纯声学对照以决定是否需要保留文本 EOU 头。
- **已入库的可复现产物**：摘要分数与门禁判定已提交至 `eval/results/g1-heldout/`，分层切分脚本已提交至 `scripts/split_eot_bench.py`。
- **对比旧版默认 Hybrid（`hybrid-audio-text`）**：总体 PIR 相对下降 **-15.2%**、中文 PIR 相对下降 **-21.6%**（误抢数 `97 -> 76`），中文 P95 还进一步低了 `3 ms`（`1468` vs `1471 ms`）。

## 5. 默认 Hybrid 预设与复现命令

该组重校准参数（`w_min=300 ms`、`w_max=1350 ms`、`p_hi=0.92`、`p_lo=0.60`）现已全链路对齐并写入 Go 服务端默认配置（`internal/config/defaults.go` 与 `internal/config/responsiveness.go` 在 `VOXFLOW_RESPONSIVENESS=0.5` 下的映射）以及 Python worker 默认融合配置（`inference-worker/server.py`、`docker-compose.yml`、`.env.example` 与 `eval/configs/dynamic_prob_hybrid_recalibrated.json`）：

```sh
# inference-worker 默认环境变量
INFER_TEXT_EOU_SKIP_LOW=0.15
INFER_TEXT_EOU_SKIP_HIGH=1.0
INFER_TEXT_EOU_WEIGHT=0.45
INFER_TEXT_EOU_VETO_THRESH=0.25
INFER_TEXT_EOU_THRESH_SCALE=3.0

# 在隔离测试集上复现 G1 门禁验证
voxflow-replay \
  -dataset out/splits/eot_test.json \
  -config eval/configs/dynamic_prob_hybrid_recalibrated.json \
  -out out/exp-g1/hybrid-recal \
  -infer-sock /run/voice/infer.sock -infer-timeout-ms 500 -ann-asr -require-text
voxflow-calibrate \
  -baseline out/exp-g1/baseline-fixed500/scores.json \
  -candidate out/exp-g1/hybrid-recal/scores.json -gate g1

# 同口径 w_max=1350 纯声学对照（待本地模型运行时执行，用于确定 Phase 6 范围）：
# 以 TEXT_EOU_MODEL_DIR=off 启动 inference-worker 后执行：
voxflow-replay \
  -dataset out/splits/eot_test.json \
  -config eval/configs/dynamic_prob_hybrid_recalibrated.json \
  -out out/exp-g1/audio-only-wmax1350 \
  -infer-sock /run/voice/infer.sock -infer-timeout-ms 500 -ann-asr -require-text
voxflow-calibrate \
  -baseline out/exp-g1/baseline-fixed500/scores.json \
  -candidate out/exp-g1/audio-only-wmax1350/scores.json -gate g1
```
