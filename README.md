# 多尺度语音记忆：显式读音与韵律能否帮助小模型写好中文？

**项目报告**：[report/report.pdf](report/report.pdf)（中文工作稿，ACL 单栏格式，6 页；源码 [report/report.tex](report/report.tex)）。

本研究以 Qwen3-1.7B-Base 为底座，检查显式拼音与韵律边界信息能否改善中文续写。报告先在冻结模型上做逐层线性探针与直接提问，测量模型原本拥有多少读音/边界知识；再在文本主干之外加入一条只读历史的语音分支（多尺度因果卷积、可学习查询记忆、第 7 层语义融合、第 14/21 层及 LM Head 前读取），并用困惑度、探针、Skywork 奖励、Distinct-2、重复四元组与 MAUVE 评测其效果。

> 说明：仓库同步的是当前研究稿与代码快照；V3 修正后的脚本在 `experiments/V3/`（语音分支只输入拼音/边界 embedding，边界编码已接入训练与生成回填，完整模型预训练从已有 E45 检查点热启动）。仓库不包含原始版权语料、模型权重和服务器凭据。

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
