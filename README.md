# 多尺度语音记忆：显式读音与韵律能否帮助小模型写好中文？

**项目报告**：[report/report.pdf](report/report.pdf)（中文工作稿，ACL 单栏格式，6 页；源码 [report/report.tex](report/report.tex)）。

本研究以 Qwen3-1.7B-Base 为底座，检查显式拼音与韵律边界信息能否改善中文续写。报告先在冻结模型上做逐层线性探针与直接提问，测量模型原本拥有多少读音/边界知识；再在文本主干之外加入一条只读历史的语音分支（多尺度因果卷积、可学习查询记忆、第 7 层语义融合、第 14/21 层及 LM Head 前读取），并用困惑度、探针、Skywork 奖励、Distinct-2、重复四元组与 MAUVE 评测其效果。

> 说明：仓库同步的是当前研究稿与代码快照；V3 修正后的脚本在 `experiments/V3/`（语音分支只输入拼音/边界 embedding，边界编码已接入训练与生成回填，完整模型预训练从已有 E45 检查点热启动）。仓库不包含原始版权语料、模型权重和服务器凭据。

## V3 实验结果（截至 2026-12-24 04:36，种子 42 为主）

所有 PPL 由测试集平均负对数似然 `exp(test_nll)` 计算；V3 结果使用修正后的语音分支（只输入拼音/边界 embedding），旧 V2/E6 数字不再使用。

> **画图提示**：绘图可以直接用 PPL 作纵轴，`PPL = exp(test_nll)`；预训练曲线中间的每次 `test_loss` 也按 `exp(test_loss)` 换算成测试 PPL。`test_loss` / `test_nll` 与 PPL 是同一组数的两种尺度，原始 `test_nll` 会保留在 CSV 中。不要把 `train_window` 换算成 PPL——它包含 KL 与辅助头损失，不是纯语言模型 NLL。

### 完整模型 P / F / S

| 实验 | test_nll 种子42 | PPL 种子42 | test_nll 种子43 | PPL 种子43 | 两seed平均 PPL |
|---|---:|---:|---:|---:|---:|
| P 完整预训练 | 3.561253 | 35.2073 | 3.560294 | 35.1735 | 35.1904 |
| F0 无局部拼音 | 3.559643 | 35.1506 | 3.555314 | 34.9988 | 35.0747 |
| F1 局部拼音 0.1 | 3.559404 | 35.1422 | 3.556766 | 35.0497 | 35.0959 |
| S F1 + stress 0.05 | 3.559768 | 35.1550 | 3.557773 | 35.0850 | 35.1200 |

### 从头预训练曲线（Pcurves，种子 42，每变体测试集评测 10 次）

所有变体按相同配方从头预训练（`full` 为完整语音分支：真实拼音 + 边界 + 历史分布头；`perm` 置换拼音；`nobnd` 无边界输入与边界监督；`randbnd` 边界标签全局随机置换（固定种子，类别分布不变）同时用于输入和边界辅助头；`bndw` 边界辅助损失权重由 0.05 提到 0.2；`nopy` 无拼音输入与历史分布头；`text` 无语音分支；`rf32/rf64/rf128` 为 `full` 换感受野并启用长度门控/尺度先验）。中间 `test_loss` 与最终 `test_nll` 均按 `PPL = exp(loss)` 换算：

| 变体 | 最终 test_nll | 最终 PPL | 状态 |
|---|---:|---:|---|
| full | 3.561439 | 35.2138 | 完成 |
| perm | 3.560916 | 35.1954 | 完成 |
| nobnd | 3.560513 | 35.1812 | 完成 |
| randbnd | 3.560569 | 35.1832 | 完成 |
| bndw | 3.564591 | 35.3250 | 完成 |
| nopy | 3.559513 | 35.1461 | 完成 |
| text | 3.561976 | 35.2327 | 完成 |
| rf32 | 3.561630 | 35.2205 | 完成 |
| rf64 | 3.561743 | 35.2245 | 完成 |
| rf128 | 3.561873 | 35.2291 | 完成 |

- 原始曲线 JSONL：`results/curves/Pcurves_{变体}-42.jsonl`；整理后的长表（含 `train_window`、各次 `test_loss` 与 `PPL` 列）：`results/v3_pretrain_curves_seed42.csv`。

### 微调曲线（Svar，从 `Pcurves/full-42` 检查点出发，种子 42，每变体测试集评测 10 次）

所有微调都在 `full-42` 预训练检查点上训练 2 个 epoch，与预训练曲线使用相同的 9 个中间 `test_loss` 评测位置加最终 `test_nll`：

| 变体 | 最终 test_nll | 最终 PPL | 状态 |
|---|---:|---:|---|
| Sfull（stress 0.05 + 局部拼音 0.1） | 3.559967 | 35.1620 | 完成 |
| Srand（随机 stress 0.05） | 3.560092 | 35.1664 | 完成 |
| Srf32（从 full 换 RF32 微调） | — | — | 排队 |
| Srf64（从 full 换 RF64 微调） | — | — | 排队 |
| Srf128（从 full 换 RF128 微调） | — | — | 排队 |
| Sperm（从 perm 检查点微调） | — | — | 排队 |

- 原始曲线 JSONL：`results/curves/Svar_{变体}-42.jsonl`；整理后的长表：`results/v3_svar_curves_seed42.csv`。每个 `Svar` 运行同时写 `runs/Svar/{变体}-42/curve.jsonl`（含每 100 步训练损失、每 1000 步固定集探针、9 次中间 `test_loss` 与最终 `test_nll`）。

### 生成质量（Sfull 与 full 基线，同一 505 条测试前缀，贪心最多 128 词元）

| 模型 | Skywork 奖励均值 | 95% CI | distinct-2 | 重复四元组 rep-4 |
|---|---:|---|---:|---:|
| Sfull（stress 微调） | -7.5842 | [-7.8623, -7.2990] | 0.2575 | 0.5587 |
| full（预训练基线） | -7.7151 | [-7.9826, -7.4440] | 0.2564 | 0.5597 |

配对差 Sfull − full：奖励 +0.1309（95% CI [-0.1448, 0.4147]，wins/ties/losses = 249/33/223，区间跨 0）；两模型均生成到 128 词元上限（mean_len = 128.0）。原始统计见 `results/generation_Sfull-42.json`、`results/generation_full-42.json`，续写见 `results/curves/{Sfull,full}-42.continuations.jsonl`；MAUVE 未运行（老服务器环境缺 `mauve` 模块）。

### 组件消融与感受野（种子 42，从头训练，不使用 P 检查点）

| 实验 | test_nll | PPL | 说明 |
|---|---:|---:|---|
| N8 | 3.562020 | 35.2343 | 纯文本 LoRA（无语音分支，基线） |
| A8 | 3.561617 | 35.2201 | 拼音 + 末层局部读取 |
| B8 | 3.561229 | 35.2064 | 拼音 + 局部卷积读取 |
| C8 | 3.559265 | **35.1374** | 完整分支，无边界输入 |
| D8 | 3.560078 | 35.1660 | 完整分支 + 边界（RF8） |
| E8 | 3.560136 | 35.1680 | 置换拼音 + 边界 |
| D128 | 3.559628 | 35.1501 | 完整分支 + 边界（RF128，启用长度门控/尺度先验） |

### 探针复测与冻结 Qwen 测试

- 冻结 Qwen（第 2 节，已有效）：完整拼音线性探针 93.78%（第 1 层）、同策略置换拼音 85.30%、末层 60.04% vs 49.63%；单字查表 99.38%；直接提问零/双示例 0.12% / 25.05%。边界探针 F1 50.77%（去标点 38.20%），标点规则 70.05%，直接提问零/双示例 19.96% / 7.60%。
- V3 最终模型 `F1-42` 复测：拼音探针 **53.46%**（测试 71,397 位，种子 42/43/44 均值；低于冻结原模型 60.04%）；边界探针 **64.00% F1**（测试 73,038 位，种子均值；高于冻结原模型 50.77%）。few-shot 复测、F0/F1 续写质量、种子 43 消融仍在排队。

### 数据说明与不可用结果

- **Kaggle D32-42 / D64-42 结果无效**：强制 fp16 训练发散，test_nll 为 4.27/4.28（正常约 3.56）；不要用于图表或结论，已在服务器用 bf16 重跑排队。
- 旧 V2/E6 的 A/B/C/D/S/R 微调、旧 RF32/RF128、旧复测与旧生成质量均属于旧结构，不能作为 V3 最终结果。
- 机器可读的种子 42 数据见 `results/v3_figure_data_seed42.csv`。

## 目录

| 路径 | 内容 |
|---|---|
| `report/` | 中文报告 `report.pdf` / `report.tex`、图 `model.pdf` / `layers.pdf`、绘图脚本 `plots.py`、开题说明 `proposal.txt` |
| `prosody/` | 音韵编码、因果膨胀卷积、查询槽记忆、增量解码、训练与前向模块 |
| `experiments/E2/` | V1 长文本组件消融与数据预处理（`train.py`、`prepE2.py` 等） |
| `experiments/E45/` | E4 动态槽探针与 E5 纯语音预训练脚本 |
| `experiments/E6/` | V2 生成主实验脚本（E6 四组训练、生成、`after42.sh`） |
| `experiments/V3/` | 修正后的语音分支/边界 embedding 版本：完整模型预训练 `pretrain_full_v3.py`、从预训练检查点微调 `train_from_full_v3.py`、重音辅助头 `train_from_full_v3_stress.py`、组件消融与 RF 训练 `train_ablation_v3.py`、带预测边界回填的生成 `generate_v3.py`、带前缀边界预测的 few-shot 复测 `gen_e6_retest_v3.py`、探针复测 `retest_probe_v3.py`、顺序队列脚本 `run_pretrain_v3.sh` / `run_finetune_v3.sh` / `run_stress_v3.sh` |
| `experiments/V2/` | V2 组件消融、大感受野门控/尺度先验与探针脚本 |
| `experiments/eval/` | Skywork 奖励评分 `score_gen42.py`、MAUVE `mauve_gen42.py`、译文/原文 OOD 困惑度 `eval_ood_e2.py` |
| `results/` | seed 42 生成统计、Skywork 奖励评分、MAUVE 结果与 OOD 对照 JSON |
| `docs/` | 设计记录、数据接口与早期实验结果 |
| `scripts/`、`tests/`、`configs/` | 工具脚本、单元测试与配置 |

## 复现报告

在 `report/` 目录用 XeLaTeX 编译（需要 `acl.sty`，已随报告附带）：

```bash
cd report
xelatex report.tex
xelatex report.tex
```

## 运行实验代码

远端实验目录的布局为 `runs/E6`、`runs/V2` 等，模型权重与语料由使用方按许可准备；`experiments/` 保存训练/生成/评测脚本快照。生成质量评测脚本依赖本地模型 `../judge/reward`（Skywork-Reward-V2-Qwen3-8B）与 `mauve-text`。

## 主要文件来源

报告、图表与全部代码由两位作者在课程项目中整理；AI 使用与分工说明见报告末尾。
