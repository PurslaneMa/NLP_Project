"""Hierarchical CNN and a small Q-Former, with matching full and incremental paths."""

import torch
from torch import nn
from torch.nn import functional as F

from .model import Pyramid
from .objectives import WIDTH


class Scale(nn.Module):
    def __init__(self, d, n, heads):
        super().__init__()
        self.seeds = nn.Parameter(torch.randn(n, d) * 0.02)
        self.kv = nn.Linear(d, d * 2)
        self.self_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x, valid, old=None):
        # 每个时刻独立读截至该处的记忆。槽之间可互相看，时间之间不能向未来看。
        # Learned slots act as queries. Keys/values come from this scale's CNN.
        # Static queries mean prefix softmax can be accumulated exactly in O(T).
        b, t, d = x.shape
        k, v = self.kv(x).chunk(2, -1)
        q = self.seeds
        q = q + self.self_attn(q, q, q, need_weights=False)[0]
        score = 6 * (F.normalize(k.float(), dim=-1) @ F.normalize(q.float(), dim=-1).T)
        weight = score.float().exp() * valid[..., None]
        denom = weight.cumsum(1)
        numer = (weight[..., None] * v.float()[:, :, None]).cumsum(1)
        if old is not None:
            numer = numer + old[0]
            denom = denom + old[1]
        slots = self.norm(q + (numer / denom.clamp_min(1e-8)[..., None]).to(q.dtype))
        return slots + self.mlp(slots), (numer[:, -1:].clone(), denom[:, -1:].clone())


class Memory(nn.Module):
    def __init__(self, d, counts, heads):
        super().__init__()
        self.cnn = Pyramid(d, len(counts))
        self.scales = nn.ModuleList(Scale(d, n, heads) for n in counts)
        self.forecasts = nn.ModuleList(nn.Linear(d, WIDTH) for _ in counts)

    def forward(self, x, valid, cache=None):
        if cache is None:
            levels = self.cnn.masked(x, valid)
        else:
            if x.size(1) != 1:
                raise ValueError("streaming expects one BPE step")
            old = cache.get("buffers")
            zs, updated = self.cnn.step(x[:, 0], old)
            cache["buffers"] = [
                torch.where(valid[..., None], buf, torch.zeros_like(buf) if old is None else old[i])
                for i, buf in enumerate(updated)
            ]
            levels = [z[:, None] for z in zs]
        memories, forecasts = [], []
        for k, (bank, z, head) in enumerate(zip(self.scales, levels, self.forecasts)):
            mem, state = bank(z, valid, None if cache is None else cache.get(k))
            if cache is not None:
                cache[k] = state
            memories.append(mem.masked_fill(~valid[..., None, None], 0))
            forecasts.append(head(z).masked_fill(~valid[..., None], 0))
        return memories, forecasts


class Read(nn.Module):
    """Text hidden state queries all scales. No attention across time here."""

    def __init__(self, h, d, heads, num_scales):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, d))
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.selector = nn.Linear(d, num_scales)
        self.project = nn.Linear(d, h, bias=False)
        self.gate = nn.Parameter(torch.tensor(0.01))

    def forward(self, h, memories):
        memories, active = memories
        b, t, _ = h.shape
        q = self.query(h.float())
        weights = self.selector(q).softmax(-1)
        read = []
        for slots in memories:
            kv = slots.flatten(0, 1)
            y, _ = self.attn(q.reshape(b * t, 1, -1), kv, kv, need_weights=False)
            read.append(y.reshape(b, t, -1))
        mixed = (torch.stack(read, 2) * weights[..., None]).sum(2)
        return (self.gate.tanh() * self.project(mixed)).masked_fill(~active[..., None], 0)
