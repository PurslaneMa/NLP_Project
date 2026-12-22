"""Shapes: B batch, T BPE steps, C characters, 7 supervised channels."""

import torch
import torch.nn.functional as F

from .data import CAT, REAL

SIZES = tuple(CAT.values())
WIDTH = sum(SIZES) + len(REAL)
NAMES = tuple(CAT) + tuple(REAL)


def transform(x):
    return x.sign() * x.abs().log1p()


def decode(pred):
    parts = pred.float().split((*SIZES, 4), -1)
    labels = torch.stack([x.argmax(-1) for x in parts[:-1]], -1)
    real = parts[-1].clamp(-12, 12)
    raw = real.sign() * real.abs().expm1()
    raw = torch.cat([raw[..., :2].relu(), raw[..., 2:3], raw[..., 3:].relu()], -1)
    return torch.cat([labels, raw], -1)


def masked_mean(x, mask):
    return x.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)


def feature_loss(pred, y, known):
    """Class 0 is observed. Missing entries contribute neither loss nor gradient."""
    y = y.masked_fill(~known, 0)
    parts = pred.float().split((*SIZES, 4), -1)
    result = {}
    for i, name in enumerate(CAT):
        loss = F.cross_entropy(
            parts[i].flatten(0, -2), y[..., i].long().reshape(-1), reduction="none"
        ).view_as(y[..., i])
        result[name] = masked_mean(loss, known[..., i])
    error = F.smooth_l1_loss(parts[-1], transform(y[..., 3:]), reduction="none")
    for i, name in enumerate(REAL):
        result[name] = masked_mean(error[..., i], known[..., i + 3])
    return result


def summaries(y, known, width):
    """At t summarize t+1 ... t+width. Exclude incomplete end windows in caller."""
    y = y.masked_fill(~known, 0)
    parts = [F.one_hot(y[..., i].long(), n).float() for i, n in enumerate(SIZES)]
    data = torch.cat([*parts, transform(y[..., 3:])], -1)
    mask = torch.cat(
        [known[..., i : i + 1].expand_as(part) for i, part in enumerate(parts)] + [known[..., 3:]],
        -1,
    )

    def future(a):
        sums = a.sum(2).cumsum(1)
        stop = (torch.arange(a.shape[1], device=a.device) + width).clamp_max(a.shape[1] - 1)
        return sums[:, stop] - sums

    count = future(mask.float())
    return future(data * mask) / count.clamp_min(1), count > 0


def multiscale_loss(predictions, y, known, valid):
    # Ignore empty slots both in window widths and in the scale average.
    order = (~valid).long().argsort(dim=1, stable=True)
    rows = torch.arange(len(valid), device=valid.device)[:, None]
    valid, y, known = (v[rows, order] for v in (valid, y, known))
    losses = []
    used = []
    for k, pred in enumerate(predictions):
        pred = pred[rows, order]
        width = 2**k
        if width >= valid.size(1):
            break
        target, mask = summaries(y, known, width)
        complete = F.pad(valid[:, width:], (0, width))
        mask = mask & complete[..., None]
        used.append(mask.any())
        losses.append(masked_mean((pred.float() - target).square(), mask))
    return sum(losses) / torch.stack(used).sum().clamp_min(1) if used else y.new_zeros(())


def text_losses(model, states, tokens, valid, reference=None, chunk=32):
    """Avoid retaining T x vocab logits during training. Recompute blocks in backward."""
    from torch.utils.checkpoint import checkpoint

    live = valid[:, 1:]
    h = states[:, :-1][live]
    labels = tokens[:, 1:][live]
    ref = reference[:, :-1][live] if reference is not None else None
    if labels.numel() == 0:
        raise ValueError("text training needs at least two tokens")

    def block(x, target, frozen):
        logits = model.lm_head(x.to(model.lm_head.weight.dtype)).float()
        ce = F.cross_entropy(logits, target, reduction="sum")
        kl = ce.new_zeros(())
        if frozen is not None:
            with torch.no_grad():
                base = model.lm_head(frozen.to(model.lm_head.weight.dtype)).float().softmax(-1)
            kl = F.kl_div(logits.log_softmax(-1), base, reduction="sum")
        return torch.stack([ce, kl])

    totals = []
    for start in range(0, len(labels), chunk):
        sl = slice(start, start + chunk)
        args = h[sl], labels[sl], (ref[sl] if ref is not None else None)
        totals.append(
            checkpoint(block, *args, use_reentrant=False)
            if torch.is_grad_enabled()
            else block(*args)
        )
    return torch.stack(totals).sum(0) / len(labels)
