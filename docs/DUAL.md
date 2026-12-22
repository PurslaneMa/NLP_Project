# 双卡预实验与跨机器复现

在仓库根目录运行，使用同一份 Qwen3-1.7B-Base、tokenizer.json 和普通中文数据。单卡机器只需把 CUDA_VISIBLE_DEVICES 改成当地的空闲卡号，两个独立命令可以分机运行。Q 诊断依赖 Base 试训生成的初始和最终检查点。

本轮输入来自 [UD Chinese GSDSimp](https://universaldependencies.org/treebanks/zh_gsdsimp/index.html) 的 train 文件，取前 500 行以 `# text = ` 开始的完整句子，删除该行前缀并保留 LF。源语料采用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)，转换时去除语法标注。优先在两台机器上复制同一份提取文件并比对哈希。分组只用于预实验，正式评测应按作品或来源隔离。

~~~bash
sha256sum ../data/pilot500.txt ../base/model.safetensors
# cdf48d274e06579c47086816874f0ec36c0dfa8e1a1a59f174040f7f6be658ba
# 6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841
args=(--base ../base --batch 2 --limit 500 --corpus ../data/pilot500.txt --seed 42 --epochs 8)
CUDA_VISIBLE_DEVICES=0 python -m prosody.pilot "${args[@]}" --updates 16 --length 128 --steps 32 --out runs/base01
CUDA_VISIBLE_DEVICES=1 python -m prosody.random_probe "${args[@]}" --out runs/random01
CUDA_VISIBLE_DEVICES=0 python -m prosody.q_probe runs/base01
~~~

## 区分两类检验

1. Base 与随机模型的 layers.csv 逐层比较。第 0 层是嵌入对照，目标是当前 BPE 末字的自动读音。核对 run.json 的语料、分词器哈希、划分参数，按同层同组比较，尤其观察 unseen 组。随机模型只能控制架构与字词身份，不能消除所有语料偏差。
2. q_bag.json 读取最后一个有效位置的上下文化 Q 槽，在每个尺度内平均，另做多尺度拼接。目标是截至此处整个输入中声母、韵母和声调各自的归一化频数。每个尺度都能汇总完整前缀，尺度名表示 CNN 感受野。冻结表示，仅在训练集拟合线性岭回归。分数为 1 − 验证平方误差 / 训练均值预测的验证平方误差。1 表示完美重建，0 与均值基线相当，负数更差。

initial 是同一次试训之前的 Q，phonetic 是试训后的 Q。all 拼接所有尺度，shuffled 仅错开训练表示与目标的对应关系。Q 已读取显式拼音，高分只能说明频数信息可以读出。该指标不检验语序、重音、停顿或生成质量。要验证模型是否使用这些信息，还需固定预算，对比真实拼音、打乱拼音和纯文字组的续写结果。

## 后续消融分工

| 组 | 内容 | 前置条件 |
|---|---|---|
| A、B | 未微调底座、纯文字 LoRA | 统一文字训练与评测切分 |
| C | 参数量匹配的文字网络 | 先核对可训练参数与计算量 |
| D、H | 真实拼音、打乱拼音 | 固定扰动种子和音节位置掩码 |
| E、F、G、I | 仅韵律、拼音与韵律、完整层级、打乱韵律 | partner 标注，明确 F 去掉层级记忆 |

上述分组是后续设计，首轮只跑 Base、随机对照、拼音试训和 Q 诊断。跨机比较时记录代码版本、数据哈希、训练 token 数、种子、精度和评测设置。先在两台机器上复跑同一小批基线，检查数值差异，再分配不同组。
