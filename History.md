# 历史拼音与中文生成

## 这次实际跑了什么

用 Qwen3-1.7B-Base 做下一 token 预测。原文不变，拼音由当前 BPE 步结束时可见的前缀提取，分别编码声母、韵母和声调。一个 BPE 步可对应多个汉字。只把本步新完成的字符写入记忆，不用后文纠正已写入的多音字。缺失发音不推进 CNN。每个有效位置的小 Transformer 先合并本 token 内的发音，再经卷积提取 1 至 128 的八个尺度。38 个查询分配为 16、8、4、2、2、2、2、2。各尺度分别对截至当前的特征加权汇总。第 14、21 层读取汇总结果，影响下一 token 分布。当前 CNN 输出没有独立的直连分支。没有拼音目标、韵律头损失、人工重音、时长、对抗或奖励训练。

## 训练与对照

小语料取原 zh20k 划分，训练 14,000 句，验证 3,000 句，测试 3,000 句。固定训练次序和分批种子，同数据和同种子用相同批次。每轮 284,384 个目标，训练 3 轮。AdamW 学习率 0.0001，梯度裁剪 1，LoRA 秩 8，适配所有层 q_proj 和 v_proj。每约 100 步记录训练窗口、固定 384 条验证句，每轮用完整验证集 NLL 选最佳检查点。测试只用于结果比较。最终 NLL 对所有有效文字目标按 token 加权，单位为 nat。句级配对区间使用 5,000 次重采样，不含训练随机性或跨来源不确定性。

| 名称 | 对照解释 |
|---|---|
| text | 纯文字 LoRA |
| real | 真实拼音、分层 CNN 和 Q、LoRA |
| random | 同架构，把有读音的汉字按 Unicode 码位固定映射为随机三元组。保留字身份线索，未严格保持真实拼音频率 |
| constant | 同架构，把有发音的位置统一编码，仍保留位置、发音数量和分词结构 |
| flat | 单尺度 38 个 Q 和真实拼音。与分层组等查询数，模块数和参数量不同 |
| frozen | 冻结 Base，关闭 LoRA，训练拼音编码器、分层 CNN、Q 和跨注意力读取层 |
| notone | 保留声母韵母，把有效声调统一设成 1 |

种子 42 的真实拼音对文字、随机编码、常量编码测试 NLL 差值分别为 −0.005570、−0.000532、−0.003313。对应 95% 句级配对区间为 [−0.007145, −0.004026]、[−0.001409, 0.000379]、[−0.004393, −0.002270]。有字身份信息的随机码能重现多数提升。未证明真实读音优势。验证集与测试集对单尺度和分层模型的排序不一致。这里没有测自由生成偏好。

## 夜间队列

远端项目 /mnt/nlp/NLP，结果在 runs/history。gpu-0.log 和 gpu-1.log 记录启动和异常，report.html 在队列运行期间约每 90 秒重新生成。每组目录保存 curve.jsonl 和仅含可训练参数的 best.pt。进程脱离 SSH 运行，重启不会自动恢复。night.sh 跳过已有目录，失败重试需要新目录。两张卡独立训练。种子 42 的 text、real 先在队列外运行，再启动 night.sh。第二种子 43 在小数据复跑 text、real、random，另补一个种子 42 的 notone。

大语料源为原有的 [中文 TTS 前端文本](https://huggingface.co/datasets/jackiexiao/tts-frontend-dataset/tree/main/zh_cn)，本轮移除 #1 到 #4 标记。按去标点和空格的字母数字串去重，隔离先前保留集与 DEBATE，不保证同作品、相近句式隔离。大语料复用小语料验证集、测试集，因已多次比较，属于开发评估。正式结论还需要独立来源。预处理后 260,502 句训练，每轮 6,445,712 个预测目标，仅 87 句达到 128 个有效发音 token。两个种子各跑 text、real、random、constant、frozen、flat，每组两轮。未把短句强行拼成长文。

## 文件

项目根目录中使用 precache.py 生成前缀缓存，history_data.py 生成扩展文本，history_run.py 运行实验。示例命令如下，已有同名目录会被保护。

~~~bash
python precache.py ../data/extended/zh20k.txt runs/history/zh.jsonl
python history_data.py
python precache.py runs/history/all.txt runs/history/all.jsonl
python history_run.py real --data all --seed 42 --epochs 2 --budget 1280
python night_report.py
~~~

本地 history_run.py 包含 --rescore 分支。远端在训练启动后另存相同训练逻辑的 history_eval.py 供逐句复核。paired.py 读取复核后的 test.npy。trace_history.py 读取种子 42 的 text、real 检查点生成 trace.json。history.html 已内嵌该快照，可离线查看。曲线图脚本在有微软雅黑的 Windows 环境运行。
