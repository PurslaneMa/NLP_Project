# 网络资源使用情况（与 GitHub README 同步）

本文件对应报告“网络资源使用情况”一节，内容与 GitHub README 同节一致。

本节对应报告“网络资源使用情况”一节。下列为本项目实际用到的外部网络资源；所有原始语料与模型权重均不随 GitHub 仓库分发，需使用方按各自许可获取，仓库仅保留脚本与实验数据导出。

### 数据与语料

| 资源 | 来源 | 用途 |
|---|---|---|
| TTS Frontend Dataset 中文韵律文件 | https://huggingface.co/datasets/jackiexiao/tts-frontend-dataset/blob/main/zh_cn/prosody.txt | 短句语料：去标记/去重后训练 20,000 句、开发 1,000 句、测试 2,970 句；用于拼音/边界线性探针、直接提问复测与预训练诊断 |
| Chinese Literature Long Context | https://huggingface.co/datasets/hakimi20274/chinese-literature-longcontext-1b | 长文本续写语料：按作品划分、去重后取 513 词元窗口（训练 11,847 / 开发 549 / 测试 505 窗），用于完整模型预训练、微调与生成评测 |
| Xuges 散文 | 项目从公开网络收集整理的散文文本（不随仓库分发） | 长文本续写语料补充；与上项统一按作品划分、去重后构造窗口 |
| 合成/派生数据 | 由上述语料经项目脚本生成 | 拼音/边界对齐标签 `y.npy`、历史拼音分布、长度窗口等；仅保存脚本与结果，不保存原始语料 |

### 模型与评测器

| 资源 | 来源 | 用途 |
|---|---|---|
| Qwen3-1.7B-Base | HuggingFace `Qwen/Qwen3-1.7B-Base`（Qwen3 技术报告 arXiv:2505.09388） | 冻结文本主干（28 层，隐藏维 2048），仅训练 LoRA、读取器与语音分支 |
| Skywork-Reward-V2-Qwen3-8B | HuggingFace `Skywork/Skywork-Reward-V2-Qwen3-8B` | 生成质量评测的 Skywork 奖励模型（服务器本地路径 `../judge/reward`；不随仓库分发） |

### 软件、库与服务

| 资源 | 来源 | 用途 |
|---|---|---|
| PyTorch、Transformers、tokenizers、NumPy | 官方 PyPI/GitHub 发布 | 训练、增量解码、分词与数值计算 |
| pypinyin、G2pM | PyPI/GitHub 开源实现 | 拼音转写/对齐参考与拼音标签生成校验 |
| MAUVE（`mauve-text`） | PyPI/GitHub（`kiss3g/mauve-text`）；依赖 scikit-learn、scipy、faiss-cpu 等 | 生成质量评测的 MAUVE 指标（特征使用冻结 Qwen 末层表示） |
| acl.sty（ACL 样式文件） | ACL 官方样式仓库（`acl-org/acl-style-files`） | 论文 LaTeX 排版 |
| SwanLab | https://swanlab.cn | 训练过程曲线/指标记录（项目 `PurslaneMa/Mandarin-Prosody`） |

### 说明

- 本项目的图均由实验数据自行绘制，未使用外部图片、游戏素材或第三方图表。
- 预训练/微调脚本、语音分支与 Bridge 结构、边界/拼音辅助头、2×2 交互与边界输入来源评测脚本均为本项目自行实现（参考文献方法见报告参考文献：LoRA、BLIP-2、ChineseBERT 等，仅作方法参考，未直接复制其代码/权重）。
- 重音监督实验使用的是合作者文本模型给出的伪标签，不是外部网络数据或人工重音金标；报告与 README 中均按“文本模型伪标签”标注。
- 详细实验数据与脚本见 `results/` 与 `experiments/V3/`（以及本仓库同步的 `V3_latest` 脚本）。

