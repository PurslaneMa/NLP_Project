"""Run from the repository root with python -m prosody.pilot."""

import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path
import torch
from torch.nn import functional as F
import transformers
from tokenizers import Tokenizer
from .data import collate
from .factory import build, config, total
from .generate import generate
from .objectives import text_losses
from .phonetics import align, ids, readings
from .pilot_probe import prepare, probe
from .robustness import pairs

BASE = "Qwen/Qwen3-1.7B-Base"
FOLLOWUP = {
    "请在截止日期前提交申请。": "逾期送达的材料将不予受理。",
    "法律保障每个人的基本权利。": "受到侵害时，可以依法寻求救济。",
    "书桌上放着一只花瓶。": "瓶里插着两枝刚摘的玫瑰。",
    "请仔细阅读这份声明。": "如有异议，请在签字前提出。",
    "我去医院看病。": "医生给我开了两盒药。",
    "我们需要研究这个问题。": "先收集数据，再验证假设。",
    "这座城市的历史很悠久。": "城墙最早可以追溯到宋代。",
    "老师正在教室里讲课。": "同学们认真地做着笔记。",
}


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("../base"))
    p.add_argument(
        "--download",
        action="store_true",
        help="fetch Base into a new or incomplete local directory",
    )
    p.add_argument("--tiny", action="store_true", help="CPU pipeline check with random weights")
    p.add_argument("--tokenizer", type=Path, help="tiny mode only")
    p.add_argument("--corpus", type=Path, default=Path("examples/pilot.txt"))
    p.add_argument("--out", type=Path, required=True)
    for name, value in dict(
        seed=42, limit=1000, batch=4, epochs=8, steps=32, length=128, updates=8
    ).items():
        p.add_argument("--" + name, type=int, default=value)
    a = p.parse_args(argv)
    if (a.download and a.tiny) or (a.tokenizer and not a.tiny):
        p.error("use --tokenizer only with --tiny, --download only with real Base")
    if min(a.batch, a.epochs, a.steps, a.updates) < 1 or a.limit < 10 or not 2 <= a.length <= 2048:
        p.error("invalid sizes")
    a.device = "cpu" if a.tiny else "cuda:0"
    return a


def dump(a, name, data):
    path = a.out / name
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n",
        encoding="utf8",
    )


def digest(path):
    with path.open("rb") as f:
        return (
            hashlib.file_digest(f, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else hashlib.sha256(f.read()).hexdigest()
        )


def inputs(a):
    if a.tiny:
        return a.tokenizer or Path("assets/tokenizer.json")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --tiny for a local check")
    if a.download:
        from huggingface_hub import snapshot_download

        if a.base.exists() and any(a.base.iterdir()):
            raise ValueError(
                "download into an empty directory or omit --download for existing weights"
            )
        snapshot_download(
            BASE, local_dir=str(a.base), allow_patterns=["*.json", "*.safetensors", "*.txt"]
        )
    cfg = config(a.base / "config.json")
    if (
        cfg.get("model_type") != "qwen3"
        or cfg["num_hidden_layers"] != 28
        or cfg["hidden_size"] != 2048
    ):
        raise ValueError("expected Qwen3 1.7B; check --base")
    return a.base / "tokenizer.json"


@torch.no_grad()
def suffix(lm, prefix, continuation, device):
    if not prefix or not continuation:
        raise ValueError("need a nonempty prefix and suffix")
    ts = torch.tensor([prefix + continuation], device=device)
    h = lm.model(input_ids=ts, use_cache=False).last_hidden_state[0, len(prefix) - 1 : -1]
    loss = sum(
        F.cross_entropy(lm.lm_head(x).float(), y, reduction="sum")
        for x, y in zip(h.split(32), ts[0, len(prefix) :].split(32))
    )
    return float(loss) / len(continuation)


@torch.no_grad()
def baseline(m, tok, test, a):
    m.eval()
    m.mode = "text"
    records = []
    count = 0
    nll = 0
    for text, ts, _ in test:
        _, parts = align(tok, text)
        cuts = [
            i
            for i in range(1, len(ts))
            if parts[i - 1]
            and tok.decode(ts[:i]) == "".join(parts[:i])
            and tok.decode(ts[i:]) == "".join(parts[i:])
        ]
        if not cuts:
            continue
        cut = min(cuts, key=lambda i: abs(i - len(ts) / 2))
        loss = suffix(m.lm, ts[:cut], ts[cut:], a.device)
        count += len(ts) - cut
        nll += loss * (len(ts) - cut)
        records.append(
            dict(
                prefix="".join(parts[:cut]),
                target="".join(parts[cut:]),
                nll=loss,
                tokens=len(ts) - cut,
            )
        )
    if not count:
        raise ValueError("no complete token boundaries for continuation")
    dump(a, "references.json", records)
    with (a.out / "generation.jsonl").open("w", encoding="utf8") as f:
        for r in records[:5]:
            out = generate(m, tok, r["prefix"], steps=a.steps)
            print(
                json.dumps(dict(prompt=r["prefix"], text=out["reply"]), ensure_ascii=False), file=f
            )
    noise = []
    for row in pairs():
        end = len(row["clean"])
        target = FOLLOWUP[row["clean"]]
        tail = align(tok, target)[0]
        clean, noisy = [
            suffix(m.lm, align(tok, row[k][:end])[0], tail, a.device) for k in ("clean", "noisy")
        ]
        noise.append(
            dict(**row, target=target, clean_nll=clean, noisy_nll=noisy, delta=noisy - clean)
        )
    dump(a, "typos.json", noise)
    by_group = {}
    for k in sorted({r["category"] for r in noise}):
        values = [r["delta"] for r in noise if r["category"] == k]
        by_group[k] = dict(n=len(values), mean_delta=sum(values) / len(values))
    return dict(nll=nll / count, ppl=math.exp(nll / count), targets=count, typos=by_group)


def example(tok, text, synthetic=False):
    ts, parts = align(tok, text)
    data = []
    prefix = ""
    for part in parts:
        prefix += part
        py = readings(prefix)[len(prefix) - len(part) :]
        data.append([(ids(v), [0] * 7 if synthetic and v else [None] * 7) for v in py])
    return ts, data


def batch(samples, device):
    return tuple(v.to(device) for v in collate(samples))


def benchmark(m, tok, train, a):
    # Use full Stage 4 + LoRA with dummy labels only to measure resources.
    # Never carry the resulting weights into a scientific run.
    m.mode = "full"
    m.configure(4, True)
    m.train()
    m.lm.eval()
    m.use_checkpoint = True
    saved = {k: p.detach().cpu().clone() for k, p in m.named_parameters() if p.requires_grad}
    opt = torch.optim.AdamW((p for p in m.parameters() if p.requires_grad), lr=0.0003)
    ts, data = [], []
    i = 0
    while len(ts) < a.length:
        x, y = example(tok, train[i % len(train)][0], True)
        ts.extend(x)
        data.extend(y)
        i += 1
    b = batch([(ts[: a.length], data[: a.length])] * a.batch, a.device)

    def sync():
        if not a.tiny:
            torch.cuda.synchronize()

    for i in range(3):
        opt.zero_grad(set_to_none=True)
        if i == 1:
            sync()
            if not a.tiny:
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
        losses, _ = m(b, retention=True)
        loss = total(losses, m.cfg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            (p for p in m.parameters() if p.requires_grad), 1.0, error_if_nonfinite=True
        )
        opt.step()
        del losses, loss, _
    sync()
    elapsed = time.perf_counter() - start
    result = dict(
        batch=a.batch,
        length=a.length,
        tokens_per_s=2 * a.batch * a.length / elapsed,
        seconds_per_update=elapsed / 2,
        peak_allocated_gib=None if a.tiny else torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=None if a.tiny else torch.cuda.max_memory_reserved() / 2**30,
    )
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        for k, p in m.named_parameters():
            if k in saved:
                p.copy_(saved[k])
    m.configure(4, False)
    return result


def phonetic(m, tok, train, test, a):
    # Train only the encoder, memory and readers. No phonetic prediction head.
    m.mode = "phonetic"
    m.observed.zero_()
    m.requires_grad_(False)
    for mod in [m.enc, m.memory.cnn, m.memory.scales, m.readers]:
        mod.requires_grad_(True)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=3e-4)

    def loss(rows):
        tokens, valid, ph, y, known = batch([example(tok, r[0]) for r in rows], a.device)
        _, mem, _ = m.prepare(ph, y, known, valid, 4)
        h = m.trunk(tokens, valid, mem)
        return text_losses(m.lm, h, tokens, valid)[0], int(valid[:, 1:].sum())

    @torch.no_grad()
    def evaluate():
        m.eval()
        sums = n = 0
        for j in range(0, len(test), a.batch):
            value, count = loss(test[j : j + a.batch])
            sums += float(value) * count
            n += count
        return sums / n

    torch.save(
        {
            "encoder": m.enc.state_dict(),
            "memory": m.memory.state_dict(),
            "config": m.cfg,
            "pilot_only": True,
        },
        a.out / "initial.pt",
    )
    before = evaluate()
    m.train()
    m.lm.eval()
    metrics = []
    for i in range(a.updates):
        opt.zero_grad(set_to_none=True)
        value, _ = loss([train[j % len(train)] for j in range(i * a.batch, (i + 1) * a.batch)])
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if i == 0:
            grad = float(m.enc.tone.weight.grad.norm())
            if not grad > 0:
                raise RuntimeError("no gradient to tone embedding")
        opt.step()
        metrics.append([float(value.detach()), float(norm)])
    assert all(p.grad is None for p in m.lm.parameters())
    after = evaluate()
    torch.save(
        {
            "encoder": m.enc.state_dict(),
            "memory": m.memory.state_dict(),
            "readers": m.readers.state_dict(),
            "config": m.cfg,
            "pilot_only": True,
        },
        a.out / "phonetic.pt",
    )
    return dict(
        initial_validation_nll=before,
        final_validation_nll=after,
        tone_grad=grad,
        train_nll_gradnorm=metrics,
    )


def run(a):
    torch.manual_seed(a.seed)
    if a.tiny:
        torch.set_num_threads(2)
    if a.out.exists():
        raise FileExistsError("use a new --out directory")
    path = inputs(a)
    tok = Tokenizer.from_file(str(path))
    with a.corpus.open(encoding="utf-8-sig") as f:
        train, test, stats = prepare(f, tok, a.seed, a.limit)
    if sum(len(r[2]) for r in train + test) > 50000:
        raise ValueError("reduce --limit to fit the CPU feature cache")
    a.out.mkdir(parents=True)
    info = dict(
        args=vars(a),
        tiny_random=a.tiny,
        python=platform.python_version(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        device="CPU" if a.tiny else torch.cuda.get_device_name(),
        tokenizer_sha256=digest(path),
        corpus_sha256=digest(a.corpus),
        train_lines=len(train),
        validation_lines=len(test),
        tokenizer=stats,
    )
    dump(a, "run.json", info)
    cfg = config("configs/tiny.json" if a.tiny else "configs/qwen.json")
    m = build(
        cfg, 4, None if a.tiny else str(a.base), tok.get_vocab_size(), a.device, adapters=False
    )
    info["dtype"] = str(m.lm.dtype)
    print("RANDOM CPU CHECK" if a.tiny else "QWEN BASE PILOT", flush=True)
    for name, fn in [
        ("baseline", lambda: baseline(m, tok, test, a)),
        ("probe", lambda: probe(m.lm, train, test, a)),
        ("resources", lambda: benchmark(m, tok, train, a)),
        ("phonetic", lambda: phonetic(m, tok, train, test, a)),
    ]:
        info[name] = fn()
        dump(a, "run.json", info)
        if name == "probe":
            from .pilot_probe import plot

            plot(a)
        print(name, info[name], flush=True)
    print("PILOT_OK", a.out, flush=True)


if __name__ == "__main__":
    run(options())
