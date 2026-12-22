"""Frozen Q-memory probes. Histograms ignore order. Use a pilot run directory."""

import argparse
import json
from pathlib import Path
import torch
from tokenizers import Tokenizer
from .pilot import example, batch, digest
from .pilot_probe import prepare, SIZES
from .system import SpeechModel


def bags(ph):
    # Exactly the readings available to the causal encoder, including zero initials.
    output = []
    for j, (size, start) in enumerate(zip(SIZES, (2, 2, 1))):
        idx = ph[..., j] - start
        mask = (idx >= 0) & (ph[..., 2] > 0)
        counts = (torch.nn.functional.one_hot(idx.clamp_min(0), size) * mask[..., None]).sum((1, 2))
        output.append(counts.float() / counts.sum(1, keepdim=True).clamp_min(1))
    return torch.cat(output, 1)


@torch.no_grad()
def extract(model, samples, device):
    features = []
    ys = []
    for i in range(0, len(samples), 8):
        _, valid, ph, y, k = batch(samples[i : i + 8], device)
        _, (slots, active), _ = model.prepare(ph, y, k, valid, 4)
        last = (active * torch.arange(valid.size(1), device=device)).amax(1)
        if not active.any(1).all():
            raise ValueError("empty phonetic input")
        xs = [s[torch.arange(len(last), device=device), last].mean(1) for s in slots]
        features.append(torch.stack(xs, 1))
        ys.append(bags(ph))
    return torch.cat(features), torch.cat(ys)


def evaluate(x, y, n):
    # Linear ridge decoder, with intercept and normalization fitted on training only.
    x = x.double()
    y = y.double()
    x = (x - x[:n].mean(0)) / x[:n].std(0, unbiased=False).clamp_min(1e-6)
    m = y[:n].mean(0)
    u = x[:n]
    gram = u.T @ u + 0.1 * n * torch.eye(u.size(1), device=x.device, dtype=x.dtype)
    w = torch.linalg.solve(gram, u.T @ (y[:n] - m))
    error = (x[n:] @ w + m - y[n:]).square()
    ref = (y[n:] - m).square()
    return {
        k: float(1 - e.sum() / d.sum()) if d.sum() > 0 else None
        for k, e, d in zip(("initial", "final", "tone"), error.split(SIZES, 1), ref.split(SIZES, 1))
    }


def main(folder):
    meta = json.loads((folder / "run.json").read_text(encoding="utf8"))
    args = meta["args"]
    path = Path(args["corpus"])
    tokenfile = (
        Path(args["tokenizer"] or "assets/tokenizer.json")
        if args["tiny"]
        else Path(args["base"]) / "tokenizer.json"
    )
    if digest(path) != meta["corpus_sha256"] or digest(tokenfile) != meta["tokenizer_sha256"]:
        raise ValueError("pilot inputs changed")
    tok = Tokenizer.from_file(str(tokenfile))
    with path.open(encoding="utf-8-sig") as f:
        train, test, _ = prepare(f, tok, args["seed"], args["limit"])
    samples = [example(tok, r[0]) for r in train + test]
    device = args["device"]
    if device == "cpu":
        torch.set_num_threads(2)
    n = len(train)
    report = dict(
        train=n, validation=len(test), metric="1 - SSE / train_mean_SSE", tiny=args["tiny"]
    )
    for name in ("initial", "phonetic"):
        ck = torch.load(folder / (name + ".pt"), map_location="cpu", weights_only=True)
        model = SpeechModel(ck["config"])
        model.enc.load_state_dict(ck["encoder"])
        model.memory.load_state_dict(ck["memory"])
        model.mode = "phonetic"
        model.requires_grad_(False).to(device).eval()
        x, y = extract(model, samples, device)
        report[name] = {str(2**i): evaluate(z, y, n) for i, z in enumerate(x.unbind(1))}
        report[name]["all"] = evaluate(x.flatten(1), y, n)
        # Break the association only in the decoder training split.
        wrong = y.clone()
        wrong[:n] = y[:n].roll(n // 2, 0)
        report[name]["shuffled"] = evaluate(x.flatten(1), wrong, n)
    out = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    (folder / "q_bag.json").write_text(out, encoding="utf8")
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    main(p.parse_args().folder)
