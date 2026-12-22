"""Single-device stage runner. Use python -m prosody.train --help."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

from .data import Dataset, check, collate
from .factory import build, config, total
from .generate import feedback, generate
from .objectives import NAMES, SIZES, decode, text_losses


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=int, choices=[1, 2, 3, 4], required=True)
    p.add_argument("--base", help="Local Qwen3 directory. Without this, --tiny is mandatory.")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--config")
    p.add_argument("--tokenizer")
    p.add_argument("--train", default="examples/sample.jsonl")
    p.add_argument("--valid")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--epochs", type=int, default=1, help="total including resumed epochs")
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--warm-start", help="initialize from a compatible stage checkpoint")
    p.add_argument("--transfer", choices=["full", "encoder", "encoder-cnn", "encoder-cnn-q"],
                   default="full", help="select modules for stage 3 -> 4 warm start")
    p.add_argument("--resume", help="continue same stage at an epoch boundary")
    p.add_argument("--checkpointing", action="store_true")
    p.add_argument("--bf16", action="store_true", help="CUDA bfloat16 autocast")
    p.add_argument("--no-lora", action="store_true")
    p.add_argument("--mode", choices=["full", "phonetic", "prosody", "text"], default="full")
    p.add_argument("--probe-target", choices=["current", "next"], default="current")
    p.add_argument("--history", choices=["gold", "predicted"], default="gold")
    p.add_argument("--retain", action="store_true", help="KL against the unmodified base")
    p.add_argument("--replay", help="JSONL of general-domain text, one text field per row")
    p.add_argument("--prompt")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--sample-z", action="store_true")
    p.add_argument("--generate-only", action="store_true")
    a = p.parse_args(argv)
    if bool(a.base) == a.tiny:
        p.error("choose one of --tiny and --base")
    if a.transfer != "full" and (a.stage != 4 or not a.warm_start or a.generate_only):
        p.error("partial transfer needs --stage 4 --warm-start from stage 3")
    if a.resume and a.warm_start:
        p.error("choose one checkpoint source")
    if a.stage != 4 and (
        a.mode != "full" or a.prompt or a.retain or a.replay or a.history != "gold"
    ):
        p.error("generation, ablation and retention switches are for stage 4")
    if a.mode == "text" and a.no_lora:
        p.error("text-only baseline needs LoRA")
    if a.sample_z and not a.generate_only:
        p.error("--sample-z is for explicit evaluation runs with --generate-only")
    if a.generate_only and not (a.prompt and a.warm_start):
        p.error("--generate-only needs --prompt and --warm-start")
    if a.bf16 and not a.device.startswith("cuda"):
        p.error("--bf16 needs CUDA")
    if not a.tiny and not a.generate_only and a.train == "examples/sample.jsonl":
        p.error("supply real --train data for a pretrained run")
    if min(a.epochs, a.batch, a.lr) <= 0:
        p.error("epochs, batch and learning rate must be positive")
    return a


def load_weights(model, source, transfer="full"):
    weights = source["weights"]
    # Base weights are external. No user-provided checkpoint can override them.
    if any(k.startswith("lm.") for k in weights):
        raise ValueError("base weights in adapter file")
    # Stages 2 and 3 have no Qwen-specific parameters. Only these may be new.
    expected = {k for k in model.state_dict() if not k.startswith("lm.")}
    if (source["stage"], model.stage) == (3, 4):
        new = {"hidden", "to_text", "strength", "probe", "readers", "lora"}
        expected = {k for k in expected if k.split(".")[0] not in new}
    missing, extra = expected - weights.keys(), weights.keys() - expected
    if missing or extra:
        raise ValueError(
            f"missing adapter parameters: {sorted(missing)}; unexpected: {sorted(extra)}"
        )
    if transfer != "full":
        if (source["stage"], model.stage) != (3, 4) or model.mode == "text":
            raise ValueError("partial transfer requires stage 3 -> 4 with linguistic features")
        prefixes = {"encoder": ("enc.",),
                    "encoder-cnn": ("enc.", "memory.cnn."),
                    "encoder-cnn-q": ("enc.", "memory.cnn.", "memory.scales.")}[transfer]
        weights = {k: v for k, v in weights.items() if k.startswith(prefixes)}
        if any(not any(k.startswith(p) for k in weights) for p in prefixes):
            raise ValueError("empty transfer module")
        print("stage 3 -> 4", transfer, "tensors", len(weights))
    model.load_state_dict(weights, strict=False)


def file_digest(path):
    if path is None:
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def supervision(rows, tok, stage):
    """A label only on the first token cannot supervise a next-token head."""
    from .phonetics import align

    found = [False] * len(NAMES)
    for row in rows:
        pending = [
            (i, row["prosody"].get(name) or [])
            for i, name in enumerate(NAMES)
            if not found[i] and row["prosody"].get(name) is not None
        ]
        if not pending:
            continue
        offset = 0
        if stage != 1 and not (stage == 4 and row.get("prompt")):
            _, parts = align(tok, row["text"])
            offset = len(parts[0])
        for i, values in pending:
            found[i] = any(v is not None for v in values[offset:])
        if all(found):
            break
    return found


def save(path, model, optim, epoch, signature, score, data_info):
    state = dict(
        stage=model.stage,
        data_info=data_info,
        epoch=epoch,
        signature=signature,
        best=score,
        optimizer=optim.state_dict(),
        rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        weights={k: v for k, v in model.state_dict().items() if not k.startswith("lm.")},
    )
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


class Metrics:
    def __init__(self):
        self.cm = [torch.zeros(n, n, dtype=torch.long) for n in SIZES]
        self.absolute = torch.zeros(4)
        self.count = torch.zeros(4)

    def add(self, result):
        pred, target, mask = (t.detach().cpu() for t in result)
        decoded = decode(pred)
        for i, n in enumerate(SIZES):
            use = mask[..., i]
            ix = target[..., i][use].long() * n + decoded[..., i][use].long()
            self.cm[i] += torch.bincount(ix, minlength=n * n).reshape(n, n)
        self.absolute += ((decoded - target).abs() * mask).reshape(-1, 7)[:, 3:].sum(0)
        self.count += mask.reshape(-1, 7)[:, 3:].sum(0)

    def report(self):
        result = {}
        for name, cm in zip(NAMES, self.cm):
            f1 = 2 * cm.diag() / (cm.sum(0) + cm.sum(1)).clamp_min(1)
            if cm.sum():
                result[name + "_macro_f1"] = f1[cm.sum(1) > 0].mean().item()
        for name, s, n in zip(NAMES[3:], self.absolute, self.count):
            if n > 0:
                result[name + "_mae"] = float(s / n)
        return result


def replay_batch(path, tok, limit):
    lines = [
        json.loads(s)["text"]
        for s in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if s.strip()
    ]
    if not lines:
        raise ValueError("empty replay file")
    for s in lines:
        ts = tok.encode(s, add_special_tokens=False).ids
        if not 2 <= len(ts) <= limit:
            raise ValueError("replay sample length outside limits")
        yield ts


def retention(model, ts, tok, device):
    from .phonetics import ids, readings, stream

    data = []
    prefix = ""
    for chunk in stream(tok, ts):
        start = len(prefix)
        prefix += chunk
        data.append([(ids(x), [None] * 7) for x in readings(prefix)[start:]])
    tokens, valid, ph, y, known = [t.to(device) for t in collate([(ts, data)])]
    base = model.reference(tokens, valid)
    mem = None
    if model.mode != "text":
        _, mem, _ = model.prepare(ph, y, known, valid, 4)
    h = model.trunk(tokens, valid, mem)
    h, _, _ = model.plan_step(
        h, y.new_zeros(1, model.cfg["latent"]), None if mem is None else mem[1]
    )
    return text_losses(model.lm, h, tokens, valid, base)[1]


def run_epoch(model, loader, optim, a, replay, epoch):
    training = optim is not None
    model.train(training)
    if model.lm is not None:
        model.lm.eval()
    stats, metrics = {}, Metrics()
    n, skipped, nll, tokens_seen = 0, 0, 0.0, 0
    for step, batch in enumerate(loader):
        if batch[0].size(1) > a.max_tokens:
            raise ValueError("split long sentences first")
        # A one-token sentence is usable for current probing only.
        if a.stage != 1 or model.cfg.get("probe_target") == "next":
            keep = batch[1].sum(1) > 1
            skipped += int((~keep).sum())
            if not keep.any():
                continue
            batch = tuple(t[keep] for t in batch)
        batch = tuple(t.to(a.device) for t in batch)
        if a.stage in (2, 3) and not (batch[4][:, 1:] & model.observed).any():
            skipped += len(batch[0])
            continue
        if training:
            optim.zero_grad(set_to_none=True)
        z = batch[3].new_zeros(len(batch[0]), model.cfg["latent"])
        with (
            torch.set_grad_enabled(training),
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16),
        ):
            hist = None
            if a.history == "predicted" and model.mode in ("full", "prosody"):
                # Avoid reusing no-grad cached casts during the subsequent training pass.
                with torch.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=a.bf16, cache_enabled=False
                ):
                    hist = feedback(model, batch, z)
            losses, result = model(batch, z, retention=a.retain and not replay, history=hist)
            if a.stage == 1 and not result[2].any():
                skipped += len(batch[0])
                continue
            if training and replay:
                ts = replay[(epoch * len(loader) + step) % len(replay)]
                losses["retain"] = retention(model, ts, loader.dataset.tok, a.device)
            loss = total(losses, model.cfg)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss")
        if training:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optim.step()
        if a.stage == 1:
            metrics.add(result)
        elif result[1] is not None:
            score_mask = batch[4] & model.observed
            # A deterministic end-of-sentence boundary is not an internal pause.
            spoken = (batch[2][..., 2] != 0).flatten(1)
            internal = (spoken.flip(1).long().cumsum(1).flip(1) > 1) & spoken
            score_mask[..., 1:3] &= internal.view_as(batch[2][..., 2])[..., None]
            metrics.add((result[1], batch[3][:, 1:], score_mask[:, 1:]))
        if "text" in losses:
            count = int((batch[5] if len(batch) > 5 else batch[1])[:, 1:].sum())
            tokens_seen += count
            nll += losses["text"].detach().item() * count
        for name, value in dict(losses, loss=loss).items():
            stats[name] = stats.get(name, 0.0) + value.detach().item()
        n += 1
    if not n:
        raise ValueError("no usable supervision in split; check token lengths and labels")
    report = {**{k: v / n for k, v in stats.items()}, **metrics.report(), "skipped_rows": skipped}
    if tokens_seen:
        report.update(token_nll=nll / tokens_seen, scored_tokens=tokens_seen)
    return report


def main(a):
    torch.manual_seed(a.seed)
    if a.device == "cpu":
        torch.set_num_threads(2)
    cfg = config(a.config or ("configs/tiny.json" if a.tiny else "configs/qwen.json"))
    cfg["mode"] = a.mode
    if a.stage == 1:
        cfg["probe_target"] = a.probe_target
    tokfile = Path(a.tokenizer or Path(a.base or "assets") / "tokenizer.json")
    tok = Tokenizer.from_file(str(tokfile))
    model = build(cfg, a.stage, a.base, tok.get_vocab_size(), a.device, not a.no_lora)
    model.use_checkpoint = a.checkpointing
    signature = dict(
        cfg=cfg,
        base=a.base,
        stage=a.stage,
        adapters=model.adapters,
        seed=a.seed,
        tokenizer=hashlib.sha256(tokfile.read_bytes()).hexdigest(),
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(
        "stage",
        a.stage,
        "trainable",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total",
        sum(p.numel() for p in model.parameters()),
    )
    start, best = 0, float("inf")
    optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=a.lr)
    if a.resume or a.warm_start:
        state = torch.load(a.resume or a.warm_start, map_location="cpu", weights_only=True)
        old = state["signature"]
        if old["tokenizer"] != signature["tokenizer"]:
            raise ValueError("tokenizer mismatch")
        if state["stage"] != a.stage and (state["stage"], a.stage) not in {(2, 3), (3, 4)}:
            raise ValueError("allowed stage transfers: 2->3, 3->4")
        if old["adapters"] and not model.adapters and state["stage"] == 4:
            raise ValueError("cannot silently disable an existing trained LoRA")
        compatible = dict(old, adapters=model.adapters)
        if state["stage"] == a.stage and signature != compatible:
            raise ValueError("use the original config, base, seed and LoRA mode")
        if a.generate_only and state["stage"] != 4:
            raise ValueError("generation needs a stage 4 checkpoint")
        load_weights(model, state, a.transfer)
        if a.resume:
            if signature != old:
                raise ValueError("incompatible resume")
            optim.load_state_dict(state["optimizer"])
            start, best = state["epoch"], state["best"]
            torch.set_rng_state(state["rng"])
            if state["cuda_rng"]:
                torch.cuda.set_rng_state_all(state["cuda_rng"])
    if not a.generate_only:
        data_info = dict(train=file_digest(a.train), valid=file_digest(a.valid), history=a.history)
        if a.resume:
            previous = state.get("data_info")
            if (
                previous is None
                or previous["train"] != data_info["train"]
                or previous["valid"] != data_info["valid"]
            ):
                raise ValueError(
                    "dataset changed or missing fingerprint; use --warm-start in a new directory"
                )
            # Validation with true history is not comparable to autoregressive feedback.
            if previous["history"] != a.history:
                best = float("inf")
        if (out / "last.pt").exists() and not a.resume:
            raise FileExistsError("choose a fresh run directory or --resume")
        check([a.train] + ([a.valid] if a.valid else []))

        def loader(path, shuffle):
            return DataLoader(
                Dataset(path, tok, include_prompt=a.stage == 4),
                batch_size=a.batch,
                shuffle=shuffle,
                collate_fn=collate,
            )

        train = loader(a.train, True)
        valid = loader(a.valid, False) if a.valid else None
        if not a.resume:
            covered = (
                supervision(train.dataset.rows, tok, a.stage)
                if a.mode != "text"
                else [False] * len(NAMES)
            )
            if not any(covered) and a.mode != "text":
                raise ValueError("no supervised prosody channels")
            model.observed.copy_(torch.tensor(covered))
            print("supervised channels", [n for n, k in zip(NAMES, covered) if k])
        replay = list(replay_batch(a.replay, tok, a.max_tokens)) if a.replay else []
        with (out / "runs.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(dict(args=vars(a), signature=signature, data_info=data_info)), file=f)
        for epoch in range(start, a.epochs):
            tr = run_epoch(model, train, optim, a, replay, epoch)
            va = run_epoch(model, valid, None, a, [], epoch) if valid else None
            log = json.dumps(dict(epoch=epoch + 1, history=a.history, train=tr, valid=va))
            print(log, flush=True)
            with (out / "metrics.jsonl").open("a", encoding="utf8") as f:
                print(log, file=f)
            if va and va["loss"] < best:
                best = va["loss"]
                save(out / "best.pt", model, optim, epoch + 1, signature, best, data_info)
            save(out / "last.pt", model, optim, epoch + 1, signature, best, data_info)
    if a.prompt:
        z = torch.randn(1, cfg["latent"], device=a.device) if a.sample_z else None
        sample = generate(model, tok, a.prompt, a.steps, a.temperature, z=z)
        (out / "generation.json").write_text(
            json.dumps(sample, ensure_ascii=False, indent=2), encoding="utf8"
        )
        print(sample["text"])


if __name__ == "__main__":
    main(options())
