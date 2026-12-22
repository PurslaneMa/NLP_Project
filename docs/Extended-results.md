# 拼音选词和文本韵律预实验

## 数据

从 [中文 TTS 前端数据](https://huggingface.co/datasets/jackiexiao/tts-frontend-dataset/tree/main/zh_cn) 获取 prosody.txt，322,321 行。原作者[说明](https://github.com/makerjackie/tts-frontend-dataset)未评估标注准确率。另取 [UD Chinese GSDSimp](https://universaldependencies.org/treebanks/zh_gsdsimp/index.html) 训练集。UD 为 CC BY-SA 4.0，原始数据不随包分发。所有实验限研究使用。

先从 UD 排除旧 500 句并过滤去重，得到 3,144 句。TTS 语料按连续 100 行分块打乱，删除 #1–4 标记、排除旧 500 句及 UD 子集，过滤去重后取 20,000 句。按 70% / 15% / 15% 训练、验证、测试。去重以去除标点和空格后的字母数字串为键，未做到作品级隔离。部分素材有大量专名与重复句式，不能推及所有文体。

## 冻结 Qwen3-1.7B-Base 的候选重排

历史取已完成音节，用线性头分别预测下一 BPE 候选首字的声母、韵母、本调。候选用静态首字词典，不能充分消歧。拼音分数减去训练集读音先验，按验证 NLL 从 0、0.01、0.03、0.1、0.3、1 中选择融合权重。仅重排可映射汉字的候选，总质量不变。NLL 按全部有效下一 token 位置平均，越低越好。打乱对照只打乱训练时历史与目标的配对。

| 20,000 句 | 训练 | 验证 | 测试 | 权重 |
|---|---:|---:|---:|---:|
| 原模型 | 3.633466 | 3.668870 | 3.639655 | 0 |
| 1 音节 | 3.622736 | 3.660333 | 3.631271 | 0.3 |
| 2 音节 | 3.617712 | 3.658032 | 3.629012 | 0.3 |
| 4 音节 | 3.611955 | 3.657784 | 3.628890 | 0.3 |

20,000 句上打乱对照均选 0。四音节测试差值 −0.010765，按句配对重采样 1,000 次的 95% 区间约 [−0.01273, −0.00889]。UD 上对应差值 −0.000206，区间 [−0.000320, −0.000101]，权重 0.01。区间只反映固定划分下的句子抽样，不含多重比较、近重复、训练种子或跨来源不确定性。两音节和四音节尚未做直接显著性对比。未做真实自由生成偏好测试。下一步优先做固定随机字音映射和等容量文字历史对照。

## 韵律弱标注

两层双向 GRU 从去标点的汉字序列预测 #0–4。去重并排除上述实验句与旧 500 句后，训练 201,657 句，留出尾部 5,000 句，训练四轮。只评句内位置，0 无边界、1 韵律词、2 韵律短语、3 语调短语 F1 分别为 0.953、0.836、0.516、0.718。参考答案来自同源标注，不是实测静音。模型只能做离线标注，禁止将整句双向状态直接送进自回归模型。

远端 /mnt/nlp/NLP/runs/weak01/zh20k.weak.aligned.jsonl 已通过 20,000 条接口校验。prosody.boundary 是弱边界。weak.pause_boundary_score 为 2、3 类概率之和，不等于停顿概率。weak.focus_candidates 由 jieba 词性和 TF-IDF 提出最多两个关键词，跨度左闭右开，不能替代声学重音。共 19,958 句有候选，17,310 句有内部 2 或 3 类边界。stress、pause_after、pause_ms 留空，等录音校准。原训练入口不读取 weak 字段，需另加权处理；不应将弱标注混入真人金标验收集。

## 复现

在现有项目 NLP 根目录运行。将包内 prosody 文件并入同名目录。另需 jieba==0.42.1。模型目录为 ../base。生成文件放在新目录，避免覆盖已完成的实验。prepare_extended.py 在 ../data/extended 下运行，该目录需要 prosody.txt 和名为 file5 的 UD train.conllu，上层需有 pilot500.txt。训练脚本依赖固定文件名，换路径时先调整参数。

~~~bash
python -m prosody.large_choice udnew
python -m prosody.large_choice zh20k
python -m prosody.weak_boundaries --train --input ../data/extended/zh20k.txt
python -m prosody.export_weak runs/weak01/zh20k.weak.jsonl
python -m prosody.data runs/weak01/zh20k.weak.aligned.jsonl
~~~

直接推理时将 boundary.pt 放入新目录 runs/infer，准备每行一句、每句含 1–70 个汉字的 UTF-8 文本，运行以下命令。只加载可信来源的权重。

~~~bash
python -m prosody.weak_boundaries --out runs/infer --input my_sentences.txt
~~~
