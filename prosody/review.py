"""CPU 读码实验：只做一次前向和反向，不写权重。"""

import sys

import torch
from tokenizers import Tokenizer

from .data import Dataset, collate
from .factory import build, config, total


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    tok = Tokenizer.from_file(sys.argv[1] if len(sys.argv) > 1 else "assets/tokenizer.json")
    dataset = Dataset("examples/sample.jsonl", tok)
    sample = dataset[0]
    batch = collate([sample])
    cfg = config("configs/tiny.json")
    model = build(cfg, 4, vocab=tok.get_vocab_size())
    print("原文", dataset.rows[0]["text"])
    print("分词", [tok.decode([i]) for i in sample[0]])
    for name, tensor in zip(["token", "有效位置", "拼音三元组", "韵律标签", "已知掩码"], batch):
        print(name, tuple(tensor.shape))

    # hook 只用于观察中间值。返回 None，不更改计算图。
    def show(_module, _args, result):
        slots, _ = result
        for i, group in enumerate(slots):
            print("尺度", 2**i, "个 token，记忆槽", tuple(group.shape))

    hook = model.memory.register_forward_hook(show)
    try:
        losses, (states, pred, plan) = model(batch, retention=True)
    finally:
        hook.remove()
    print("送往 LM Head 的状态", tuple(states.shape))
    print("计划", tuple(plan.shape), "逐字预测", tuple(pred.shape))
    print("损失分项", {k: round(v.item(), 5) for k, v in losses.items()})
    # 此时还没有梯度。调用 backward 后检查哪部分真的收到了训练信号。
    loss = total(losses, cfg)
    loss.backward()
    assert all(p.grad is None and not p.requires_grad for p in model.lm.parameters())
    print("底座全部冻结，梯度均为 None")
    for name, p in [
        ("声母", model.enc.initial.weight),
        ("韵母", model.enc.final.weight),
        ("本调", model.enc.tone.weight),
        ("局部卷积", model.memory.cnn.filters[0].weight),
        ("查询槽", model.memory.scales[0].seeds),
        ("跨注意力门", model.readers["1"].gate),
        ("LoRA B", model.lora["0_q_proj"].b.weight),
        ("韵律规划", model.plan[-1].weight),
        ("韵律细化", model.out[-1].weight),
    ]:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0, name
        print(f"{name} | 梯度范数 {p.grad.norm().item():.3e}")

    # 改第 3 个 token 的韵律。前两个位置须不变，后面的状态应发生变化。
    changed = [t.clone() for t in batch]
    changed[3][0, 2, 0, 0] = 0
    with torch.no_grad():
        new_states = model(changed)[1][0]
    diff = (states.detach() - new_states).abs().amax(-1)[0]
    print("修改“真”的重音后，每步隐藏状态最大绝对差", diff.tolist())
    torch.testing.assert_close(diff[:2], torch.zeros_like(diff[:2]))
    assert diff[2:].max() > 0
    print("REVIEW_OK")


if __name__ == "__main__":
    main()
