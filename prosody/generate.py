"""Single-sequence decoding with independent text KV, CNN and query caches."""

import codecs

import torch

from .objectives import NAMES, decode
from .phonetics import BYTE, ids, readings


def sample(logits, tok, decoder, eos, temp, topk, remaining):
    # Reject invalid UTF-8 continuations. Full vocabulary can include unused IDs.
    scores = logits.float().clone()
    n = tok.get_vocab_size(False)
    scores[n:] = -torch.inf
    if eos is not None and not decoder.getstate()[0]:
        scores[eos] = logits[eos]
    pending = decoder.getstate()
    while scores.isfinite().any():
        values, choices = scores.topk(min(topk, len(scores)))
        j = torch.multinomial((values / temp).softmax(0), 1) if temp > 0 else 0
        tid = choices[j].item()
        if tid == eos:
            return None, ""
        raw = bytes(BYTE[c] for c in tok.id_to_token(tid))
        try:
            part = decoder.decode(raw, final=remaining == 1)
            # Allow at most one unfinished 4-byte sequence at the right edge.
            tail = decoder.getstate()[0]
            if tail:
                needed = (2 if tail[0] < 224 else 3 if tail[0] < 240 else 4) - len(tail)
                if needed > remaining - 1:
                    raise ValueError
            return tid, part
        except (ValueError, UnicodeDecodeError):
            decoder.setstate(pending)
            scores[tid] = -torch.inf
    raise ValueError("no legal continuation")


@torch.no_grad()
def advance(model, step, valid, z, cache):
    tokens, _, ph, v, m = step
    memories = None
    if model.mode != "text" and (ph[..., 2].any() or m.any()):
        _, memories, _ = model.prepare(ph, v, m, valid[:, -1:], 4, cache)
    h = model.trunk(tokens, valid, memories, cache)
    active = torch.zeros_like(valid[:, -1:]) if memories is None else memories[1]
    return model.plan_step(h, z, active)


@torch.no_grad()
def feedback(model, batch, z):
    """Exact scheduled-history extreme: replay gold text, feed only predicted prosody."""
    tokens, valid, ph, y, known = batch[:5]
    if len(batch) > 5:
        ph = ph.masked_fill(~batch[5][..., None, None], 0)
    values, seen = torch.zeros_like(y), torch.zeros_like(known)
    cache = {}
    for i in range(tokens.shape[1] - 1):
        current = tuple(v[:, i : i + 1] for v in (tokens, valid, ph, values, seen))
        _, a, u = advance(model, current, valid[:, : i + 1], z, cache)
        nxt = ph[:, i + 1 : i + 2]
        if not nxt[..., 2].any():
            continue
        values[:, i + 1 : i + 2] = decode(model.refine(a, u, nxt)).masked_fill(nxt[..., 2:] == 0, 0)
        seen[:, i + 1 : i + 2] = (nxt[..., 2:] != 0) & model.observed
    return values, seen


@torch.no_grad()
def generate(model, tok, prompt, steps=20, temp=0.0, topk=32, z=None):
    model.eval()
    device = next(model.parameters()).device
    prompt_ids = tok.encode(prompt, add_special_tokens=False).ids
    if not prompt_ids or steps < 1 or topk < 1 or temp < 0:
        raise ValueError("empty prompt or invalid decoding arguments")
    if len(prompt_ids) + steps > model.lm.config.max_position_embeddings:
        raise ValueError("context too long")
    z = torch.zeros(1, model.cfg["latent"], device=device) if z is None else z
    decoder = codecs.getincrementaldecoder("utf-8")()
    eos = model.lm.config.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    cache, trace, text = {}, [], ""
    # Prompt prefill touches only text KV. Start a fresh reading stream for this reply.
    prefix = torch.tensor([prompt_ids], device=device)
    mask = torch.ones_like(prefix, dtype=torch.bool)
    h = model.trunk(prefix, mask, None, cache)[:, -1:]
    h, a, u = model.plan_step(h, z, torch.zeros_like(mask[:, -1:]))
    for i in range(steps):
        logits = model.lm.lm_head(h)[0, -1]
        tid, part = sample(logits, tok, decoder, eos, temp, topk, steps - i)
        if tid is None:
            break
        start = len(text)
        text += part
        triples = [ids(r) for r in readings(text)[start:]]
        ph = torch.tensor(triples or [[0, 0, 0]], device=device)[None, None]
        v = torch.zeros(*ph.shape[:-1], 7, device=device)
        m = torch.zeros_like(v, dtype=torch.bool)
        if model.mode != "text" and ph[..., 2].any():
            v = decode(model.refine(a, u, ph))
            m = (ph[..., 2:] != 0) & model.observed
        trace.append(
            dict(
                id=tid,
                text=part,
                prosody=[
                    {
                        name: (float(value) if present else None)
                        for name, value, present in zip(
                            NAMES, v[0, 0, j].tolist(), m[0, 0, j].tolist()
                        )
                    }
                    if m[0, 0, j].any()
                    else None
                    for j in range(len(part))
                ],
            )
        )
        token = torch.tensor([[tid]], device=device)
        valid = torch.ones(1, len(prompt_ids) + i + 1, dtype=torch.bool, device=device)
        h, a, u = advance(model, (token, valid[:, -1:], ph, v, m), valid, z, cache)
    return dict(text=prompt + text, reply=text, generated=trace)
