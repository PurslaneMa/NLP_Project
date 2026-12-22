# 从一个句子检查 Stage 1–4

从仓库根目录运行。第一次只看这一条命令就够了。

~~~powershell
python -X utf8 -m prosody.review
~~~

它使用示例句和本地的 Qwen 分词器。Qwen3 是四层随机模型，维度 64，未下载预训练权重。这里只做反向传播，不更新权重。脚本最后打印 REVIEW_OK 才算通过。

## 1　跟踪“我今天真的很开心！”

| 位置 | 张量 | 看什么 |
|---|---|---|
| prosody/data.py 的 collate | tokens [1,5] | 我、今天、真的很、开心、！ |
| prosody/model.py 的 TokenEncoder | phon [1,5,3,3] | 最后两维分别是每个 token 最多 3 字、每字 3 个读音 ID |
| 同一函数 | values 和 known [1,5,3,7] | 3 个类别标签 + 4 个实数，未观测和数值零分开 |
| prosody/memory.py 的 Memory | 例如 [1,5,4,32] | 这是 tiny 配置的第一层，每步 4 个槽，每槽 32 维 |
| prosody/system.py 的 plan_step | plan [1,5,16] | 3 个重音 logits + 4 个停顿 + 5 个边界 + 4 个实数 |
| 同一文件的 refine | pred [1,4,3,16] | 5 个 token 只有 4 对相邻预测。每个新 token 逐字输出 |
| prosody/objectives.py 的 text_losses | states [1,5,64] | 送进冻结的 LM Head，分块计算交叉熵。保留最后一步供自由生成 |

先看 review.py 的 loss.backward()。模型输出、损失和梯度是三件事。requires_grad 表示允许更新，grad 表示损失对这个参数的导数，optimizer.step() 才真正改权重。review 没调用最后一步。LoRA 的 B 初值为零，所以第一步 A 的梯度可能为零。

**手动干预**：脚本只把“真”的重音从 2 改成 0。前两个状态必须相同，从第三个开始才允许变化。第三个状态用于预测“开心”，因此不会用“真”的真实重音选择“真的很”。该测试证明信息能传递，不能证明改变重音能提升文字质量。

## 2　按这五个位置读主流程

1. system.py 的 configure 先冻结所有层，再按阶段打开白名单。Stage 1 只开线性头。Stage 2、3 不加载 Qwen。Stage 4 默认开新增模块和 q_proj、v_proj 的低秩残差，原权重从不加入优化器。
2. system.py 的 forward 中，先在第 t 个 token 上构造状态，预测下一步韵律计划 u。训练时 text[:, :-1] 对齐 tokens[:, 1:]，逐字预测只在选定新 token 后才读 ph[:, 1:]。仍按原生 BPE 生成，声母、韵母、本调独立查表，无拼音输出头。
3. memory.py 的 Scale 先让可学习查询槽自注意，再用该尺度的 CNN 特征作 K/V，通过前缀累加实现因果交叉注意。Read 反向用文本查询槽。CNN 窗口大小是 2^k，槽汇总的历史可以更长。层级输出在不同时间位置之间不能反向通信。
4. system.py 的 inject 临时在指定 Qwen 层自注意力输出加上门控增量，然后由原层做残差、归一化和 MLP。参考分支在 hook 移除后运行。同一个模型对象不要并发执行多个 forward。梯度重算时会重新注册 hook。
5. generate.py 的 advance、feedback、generate 分别负责一步计算、无梯度回放真实文字并预测韵律、自由采样文字并写回韵律。缓存包含原生文字 KV、卷积延迟和各尺度分子分母。整个提示只进入文字通道。生成结果的 reply 只含回答，text 兼容旧接口并保留提示。评测时只把 reply 当作候选回答。

## 3　跑通训练

~~~powershell
$env:QWEN_TOKENIZER="assets/tokenizer.json"
python -m unittest discover -s tests -v
python -X utf8 -m prosody.demo --out runs/demo01
python -X utf8 -m prosody.coverage examples/sample.jsonl
~~~

demo 使用同一个模拟样本验证阶段切换，输出目录要新建。probe 独立运行。encoder → memory → fusion → joint 依次继承参数。joint 第一轮用标签历史，第二轮从 last.pt 恢复并换成预测历史。decode/generation.json 保存每个新 token 及各字的韵律。随机模型会重复或输出其他语言。

## 4　拿到真人数据后

主实验的 ../base 指向 Qwen/Qwen3-1.7B-Base 本地权重目录。--prompt 传普通文章前缀。以下 Bash 命令在新仓库根目录执行，假定已有模型目录和独立验证集。先取小批量检查跨集合重复、类别分布和说话人隔离。没有音高或时长可以跑离散任务。coverage 统计的是字段非空和音频路径填写情况，无法确认真实音频质量。缺失项的 loss 打印为 0，评测不报该项，训练集中完全缺失的通道不会写入生成历史。

~~~bash
python -m prosody.data ../data/dataset/{train,valid,test}.jsonl
python -m prosody.coverage ../data/dataset/{train,valid}.jsonl
args=(--base ../base --train ../data/dataset/train.jsonl --valid ../data/dataset/valid.jsonl --device cuda:0 --batch 1 --bf16)
python -m prosody.train "${args[@]}" --stage 1 --out runs/current
python -m prosody.train "${args[@]}" --stage 1 --probe-target next --out runs/next
python -m prosody.train "${args[@]}" --stage 2 --out runs/enc
python -m prosody.train "${args[@]}" --stage 3 --warm-start runs/enc/last.pt --out runs/memory
python -m prosody.train "${args[@]}" --stage 4 --mode text --checkpointing --retain --epochs 2 --out runs/text
python -m prosody.train "${args[@]}" --stage 4 --checkpointing --no-lora --warm-start runs/memory/last.pt --out runs/fusion
python -m prosody.train "${args[@]}" --stage 4 --checkpointing --retain --warm-start runs/fusion/last.pt --out runs/joint
python -m prosody.train "${args[@]}" --stage 4 --checkpointing --retain --history predicted --resume runs/joint/last.pt --epochs 2 --out runs/joint
python -m prosody.train --base ../base --stage 4 --device cuda:0 --generate-only --warm-start runs/joint/last.pt --prompt '雨后的校园里，' --out runs/sample
python -m prosody.train --base ../base --stage 4 --mode text --device cuda:0 --generate-only --warm-start runs/text/last.pt --prompt '雨后的校园里，' --out runs/sample-text
~~~

以上纯文字组和联合组都开启两轮 LoRA。联合组还经过表示、层级和冻结主干的训练，需要另外记录这些开销。两条生成命令仅供流程检查，正式评测应使用留出集上的多条固定前缀。

- --warm-start 只继承模块，--resume 从 epoch 边界恢复优化器及随机状态，--epochs 表示累计目标轮数。保留原配置、种子、底座路径和 LoRA 模式。每轮保存 last.pt，有验证集才保存 best.pt。checkpoint 不含底座。
- --mode text 为纯文字 LoRA，phonetic 关闭历史韵律输入，prosody 抹去读音身份，full 同时使用两者。消融组仍需相同输入格式。phonetic、prosody 都有辅助任务，不能直接当成只改了一个参数的严格对照。
- --retain 在当前语料计算 KL(base || adapted)。--replay FILE 改用独立回放文本，每行 JSON 带 text。它约束分布，不能保证知识不遗忘。通用能力需另测。验证日志为各批损失均值，不能直接当作按 token 加权的语料 PPL。
- --history predicted 用模型预测替代历史标签，额外做逐 token 的无梯度回放，速度更慢。默认 gold 只适合诊断教师强制结果。各模式统一评估时应使用自由生成及真实盲评。
- 连续任务先做有符号 log1p 和 Smooth L1。句级后验只做统计重建和 KL，主路径用零 z，--sample-z 仅允许与 --generate-only 一起用于评估采样。未验证随机 z 的可控性。当前没有说话人归一化、端到端音频生成或 Stage 5 对抗训练。
- 原生 PyTorch LoRA 以自定义格式保存，不能直接用 PEFT 加载。默认 qwen 配置按 1.7B 设计，插入层为从 0 开始的 13、20。其他模型先核对层号。正式开跑前先验证远端 Transformers、CUDA、BF16 及峰值显存。

## 5　回归检查与结果口径

- 运行 tests/test_audit.py 和 tests/test_resume.py 时沿用上文的 unittest discover 命令。设置 QWEN_TOKENIZER 才执行真实词表与断点测试。
- current 允许单 token 句子。其余任务要求有后继位置。训练日志中的 skipped_rows 记录因长度或整批无可用监督而跳过的行数。没有可用批次时直接报错。
- 训练阶段未覆盖的标签在验证时也要屏蔽。Stage 2–4 只在第一步之后找可用监督。七通道里缺四个连续字段时，仍可训练三个离散任务。掩码看的是整个训练集，单个样本仍然按位置过滤。
- 内部停顿等级与韵律边界 Macro-F1 排除句末最后一个发音位置。训练目标仍可学习句末的收束。注意 pause_after 是离散等级，pause_ms 是连续静音时长。
- Stage 4 读取 token_nll 与 scored_tokens 获得按目标 token 加权的文本负对数似然及分母。总体 loss 还含其他任务。比较前确认 history 相同。gold 允许历史真实韵律间接携带对后文的提示，不能据此宣称纯文字续写能力提高。
- --resume 校验训练与验证文件的 SHA-256。更换数据、使用无指纹的旧检查点时，用 --warm-start 并指定新目录。切换 gold/predicted 会清空 best 比较基准。断点的可复现性只在相同数据、随机种子、设备、配置与训练策略下成立。
- 超长 token 内第 32 个位置之后复用第 32 个位置向量，保留所有字符。输入句子仍受 --max-tokens 限制。去标点与空格后相同的文本不能跨集合。检查不会识别所有改写或语义近重复。
