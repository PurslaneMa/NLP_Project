# Qwen3-1.7B-Base 首轮预实验

目标是确认真实模型能否训练、冻结底座后各层能读出多少拼音信息，以及普通中文续写的初始水平。无需 partner 标注。主实验只用 Base。入口不套对话模板，不调用远程推理服务，不上传输入和结果。

## 在 GPU 实例运行

在仓库根目录执行。使用已配好 CUDA PyTorch 和 requirements-gpu.txt 的环境。先用 nvidia-smi 确认显卡空闲。若已有官方 [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base) 权重，下面一条命令即可。目录需含 config.json、tokenizer.json 和模型权重。结构校验按[官方配置](https://huggingface.co/Qwen/Qwen3-1.7B-Base/blob/main/config.json)检查，Base 和对话版结构相同，请核对已有权重来源。

~~~bash
python -u -m prosody.pilot --base ../base --out runs/base01
~~~

若没有权重，改用这一条。需能访问 Hugging Face，目标目录应为空或尚不存在。下载后再运行可省略 --download。

~~~bash
python -u -m prosody.pilot --download --base ../Qwen3-1.7B-Base --out runs/base01
~~~

看到 PILOT_OK 才表示全部完成。每个阶段结束更新 run.json，脚本拒绝覆盖已有输出。若显存不足，用新的输出目录并改为 --batch 1 --length 64。脚本不操作云实例电源。

## 数据与参数

默认 examples/pilot.txt 是为联调编写的 60 条句子，包括银行、行人、重新、重量等读音对比。用它初测链路，不据此判断研究假设。换语料时提供获授权的 UTF-8 文本，每行一个完整句段，提前去重并保留独立正式测试集。输出包含原文片段，保存在本机。

~~~bash
python -u -m prosody.pilot --base ../base --corpus ../data/ordinary.txt --limit 1000 --epochs 8 --batch 4 --length 128 --steps 32 --updates 8 --seed 42 --out runs/base02
~~~

- limit 取前若干条可用样本，按去标点和空格的文本去重，保留 2–256 token 且有可识别读音末字的句段，至少 10 条。固定种子随机划分约 80% 训练和 20% 验证。若多句来自同一作品，应先在外部按作品分组，当前随机划分只供预实验。
- epochs 控制各层探针轮数。输入嵌入为第 0 层，之后每层分别训练线性分类器。标签用整句 pypinyin 自动获取，只评当前 token 末字，不代表预测下一个字。多音候选为单字词典中存在多个读音的字，无法替代人工消歧测试。训练频次统计全部训练字符，高频为至少 5 次，低频为 1–4 次，未见指探针训练文本中从未出现。空分组不计分。
- 特征以 FP16 暂存于 CPU，最多 5 万个可标注位置。按 29 × 2048 × 2 字节估算，5 万个位置约占 5.5 GiB，拼接时还需临时空间。超过上限时减少 limit。
- steps 是每条自由续写的 token 上限。生成用贪心解码。length 仅控制测速序列长度。测速包含一次预热和两次计时，使用 Stage 4、LoRA、梯度检查点、KL 和模拟标签。计时不包括数据准备，显存值为 PyTorch 分配和保留峰值。测完恢复新增模块参数。
- updates 是拼音分支试训步数。冻结 Qwen，关闭 LoRA，声母、韵母、声调来自已完成的前缀，只有下一文字 token 的交叉熵反向传播至编码器、CNN、Q 和读出层。没有自回归拼音预测头。记录声调表梯度和试训前后整段验证 NLL。此处与只计算参考续文的 NLL 覆盖位置不同，不能直接比较。

## 查看结果

| 文件 | 用途 |
|---|---|
| run.json | 随机种子、环境、文件哈希、token 统计、NLL、困惑度、显存、吞吐量及试训指标 |
| layers.svg 和 layers.csv | 层间曲线、分组计数、准确率、Macro-F1、训练集多数类基线 |
| references.json | 留出文本在完整字符边界附近对半切分，记录前缀、参考续文和逐条 NLL |
| generation.jsonl | 最多 5 条自由续写，prompt 和 text 分开，供盲评或另行打分 |
| typos.json | 12 对样例，对同一后续句计算扰动后 NLL 减干净 NLL，正值表示续文更难预测。分组样本不同，仅用于诊断 |
| phonetic.pt | 拼音预实验模块参数，不含底座，非正式训练的续训检查点 |

tokenizer 统计按实际语料的增量 UTF-8 解码结果计算。single_char 和 multi_char 包含标点，empty_byte_step 表示本步尚未组成任何完整字符。续文分数为 teacher forcing，无法替代自由生成盲评。

## 本地验证

~~~bash
python -m prosody.pilot --tiny --tokenizer assets/tokenizer.json --batch 2 --length 24 --epochs 2 --steps 4 --updates 2 --out runs/pilot_cpu
~~~

tiny 使用随机四层 Qwen3 和真实分词器，仅检查软件。新克隆需要单独提供 tokenizer.json。运行完整测试前设置环境变量 QWEN_TOKENIZER 指向该文件。

