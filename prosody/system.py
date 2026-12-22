"""Read forward() first. All history is aligned to the LAST completed byte of a character."""

from contextlib import contextmanager

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .memory import Memory, Read
from .model import TokenEncoder
from .objectives import WIDTH, feature_loss, multiscale_loss, summaries, text_losses


class LowRank(nn.Module):
    """Frozen linear y=Wx gets a trainable residual B(Ax). Initialization preserves y."""

    def __init__(self, linear, rank):
        super().__init__()
        self.a = nn.Linear(linear.in_features, rank, bias=False)
        self.b = nn.Linear(rank, linear.out_features, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.b(self.a(x.float()))


class SpeechModel(nn.Module):
    def __init__(self, cfg, lm=None):
        super().__init__()
        self.cfg = cfg
        # Generate only label types present in training. Persist this with adapters.
        self.register_buffer("observed", torch.ones(7, dtype=torch.bool))
        self.lm = lm
        d, heads, counts = cfg["dim"], cfg["heads"], cfg["query_counts"]
        self.enc = TokenEncoder(d, heads, cfg["encoder_depth"])
        self.memory = Memory(d, counts, heads)
        self.local_reader = Read(d, d, heads, len(counts))
        self.style = nn.Linear(cfg["latent"], d, bias=False)
        self.posterior = nn.Linear(d, 2 * cfg["latent"])
        self.plan = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, WIDTH))
        self.context = nn.Linear(d + WIDTH, d)
        self.char = nn.Linear(112, d)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, WIDTH))
        self.mode = cfg.get("mode", "full")
        self.use_checkpoint = False
        if lm is not None:
            lm.requires_grad_(False).eval()
            h = lm.config.hidden_size
            self.hidden = nn.Linear(h, d)
            self.to_text = nn.Linear(WIDTH, h, bias=False)
            self.strength = nn.Parameter(torch.tensor(0.01))
            self.probe = nn.Linear(h, WIDTH)
            self.readers = nn.ModuleDict()
            self.lora = nn.ModuleDict()
            layers = lm.model.layers
            for i, layer in enumerate(layers):
                for name in ("q_proj", "v_proj"):
                    linear = getattr(layer.self_attn, name)
                    self.lora[f"{i}_{name}"] = LowRank(linear, cfg["rank"])
            for i in cfg.get("insert_layers", [len(layers) // 2]):
                if not 0 <= i < len(layers):
                    raise ValueError("invalid insertion layer")
                self.readers[str(i)] = Read(h, d, heads, len(counts))

    def configure(self, stage, adapters=True):
        if stage in (1, 4) and self.lm is None:
            raise ValueError("stage requires Qwen")
        self.requires_grad_(False)
        active = {
            1: ["probe"],
            2: ["enc", "plan", "context", "char", "out"],
            3: [
                "enc",
                "plan",
                "context",
                "char",
                "out",
                "memory",
                "local_reader",
                "style",
                "posterior",
            ],
            4: [
                "enc",
                "plan",
                "context",
                "char",
                "out",
                "memory",
                "style",
                "posterior",
                "hidden",
                "to_text",
                "strength",
                "readers",
            ],
        }[stage]
        if stage == 4:
            if self.mode == "text":
                active = []
            if adapters:
                active.append("lora")
        for name in active:
            getattr(self, name).requires_grad_(True)
        self.stage = stage
        self.adapters = adapters
        if self.lm is not None:
            self.lm.eval()

    @contextmanager
    def inject(self, memories):
        # Scoped hooks keep HF state keys, rotary embeddings and KV cache intact.
        # Do not run simultaneous forward calls on the same model instance.
        handles = []

        def add_lora(module):
            def apply(_, args, y):
                return y + module(args[0]).to(y.dtype)

            return apply

        def add_memory(reader):
            def apply(_, args, result):
                attention, *rest = result
                delta = reader(attention, memories)
                return (attention + delta.to(attention.dtype), *rest)

            return apply

        try:
            for i, layer in enumerate(self.lm.model.layers):
                attn = layer.self_attn
                if self.adapters:
                    for name in ("q_proj", "v_proj"):
                        hook = add_lora(self.lora[f"{i}_{name}"])
                        handles.append(getattr(attn, name).register_forward_hook(hook))
                if str(i) in self.readers and memories is not None:
                    handles.append(attn.register_forward_hook(add_memory(self.readers[str(i)])))
            yield
        finally:
            for handle in handles:
                handle.remove()

    def trunk(self, ids, valid, memories, cache=None):
        def run(tokens, mask):
            with self.inject(memories):
                result = self.lm.model(
                    input_ids=tokens,
                    attention_mask=mask,
                    past_key_values=None if cache is None else cache.get("kv"),
                    use_cache=cache is not None,
                )
            if cache is not None:
                cache["kv"] = result.past_key_values
            return result.last_hidden_state

        if self.use_checkpoint and torch.is_grad_enabled() and cache is None:
            # Re-enter inject() on recomputation. No nested HF layer checkpoint.
            return checkpoint(run, ids, valid, use_reentrant=False)
        return run(ids, valid)

    def prepare(self, ph, y, known, valid, stage, cache=None):
        known = known & self.observed
        if self.mode == "prosody":
            # Keep only the presence of a spoken character, never its identity.
            ph = (ph[..., 2:] != 0).long().expand_as(ph)
        if self.mode == "phonetic":
            known = torch.zeros_like(known)
        active = valid & ((ph[..., 2] != 0).any(-1) | known.any((-2, -1)))
        x = self.enc(ph, y, known).masked_fill(~active[..., None], 0)
        if stage == 2:
            return x, None, None
        memories, forecasts = self.memory(x, active, cache)
        return x, (memories, active), forecasts

    def mask_plan(self, u):
        # 未标注过的任务不能作为未受约束的通道影响文字生成。
        mask = torch.cat(
            [self.observed[i].expand(n) for i, n in enumerate((3, 4, 5))] + [self.observed[3:]]
        )
        return u.masked_fill(~mask, 0)

    def plan_step(self, h, z, active):
        a = self.hidden(h.float()) + self.style(z)[:, None]
        u = self.mask_plan(self.plan(a))
        if self.mode == "text":
            return h, a, u
        # Keep the plan for refining the next reply character, never inject a blank.
        delta = self.strength.tanh() * self.to_text(u).to(h.dtype)
        return h + delta.masked_fill(~active[..., None], 0), a, u

    def refine(self, a, u, phon):
        # B,T,C,3 -> B,T,C,16. The sampled token supplies G2P, never gold prosody.
        if self.mode == "prosody":
            phon = (phon[..., 2:] != 0).long().expand_as(phon)
        i, f, t = phon.unbind(-1)
        e = torch.cat([self.enc.initial(i), self.enc.final(f), self.enc.tone(t)], -1)
        pos = self.enc.positions(phon.size(2), phon.device)
        context = self.context(torch.cat([a, u], -1))
        return self.out(context[:, :, None] + self.char(e) + pos)

    @torch.no_grad()
    def reference(self, tokens, valid):
        return self.lm.model(
            input_ids=tokens, attention_mask=valid, use_cache=False
        ).last_hidden_state

    def forward(self, batch, z=None, retention=False, history=None):
        tokens, valid, ph, y, known = batch[:5]
        targets = (batch[5] & valid) if len(batch) > 5 else valid
        ph = ph.masked_fill(~targets[..., None, None], 0)
        b, t = tokens.shape
        # Validation may have richer annotation than training. It must not become input.
        known = known & self.observed & targets[..., None, None]
        if t < 2 and self.stage != 1:
            raise ValueError("need >= 2 tokens")
        if self.stage == 1:
            # 当前探针读末字，预测探针只看上一个 BPE 步，并对下一跨度的首个可发音字评分。
            h = self.reference(tokens, valid)
            idx = (ph[..., 2] != 0).long() * torch.arange(1, ph.size(2) + 1, device=ph.device)
            last = idx.amax(2)
            ahead = int(self.cfg.get("probe_target", "current") == "next")
            bi, ti = torch.where(last[:, ahead:] > 0)
            target_t = ti + ahead
            ci = idx[bi, target_t].ne(0).long().argmax(-1) if ahead else last[bi, target_t] - 1
            pred = self.probe(h[bi, ti].float())
            target = y[bi, target_t, ci]
            mask = known[bi, target_t, ci].clone()
            internal = (last > 0).long().flip(1).cumsum(1).flip(1) > 1
            mask[:, 1:3] &= (internal[bi, target_t] | (ci + 1 < last[bi, target_t]))[:, None]
            return feature_loss(pred, target, mask), (pred, target, mask)

        if z is None:
            z = y.new_zeros(b, self.cfg["latent"])
        losses = {}
        memories = None
        if self.mode != "text" or self.stage != 4:
            hist, seen = (y, known) if history is None else history
            x, memories, forecasts = self.prepare(
                ph, hist, seen & targets[..., None, None], targets, self.stage
            )
            if self.stage >= 3:
                active = memories[1]
                losses["scales"] = multiscale_loss(forecasts, y, known, active)
                # Full-sentence posterior only supervises reconstruction. It never
                # touches causal text states. Fit a KL-regularized style code.
                pooled = x.sum(1) / active.sum(1, keepdim=True).clamp_min(1)
                mu, logvar = self.posterior(pooled).chunk(2, -1)
                logvar = logvar.clamp(-8, 8)
                noise = torch.randn_like(mu) if self.training else torch.zeros_like(mu)
                posterior = mu + noise * (logvar / 2).exp()
                kl = (mu.square() + logvar.exp() - 1 - logvar).mean(-1) / 2
                live = active.any(1)
                losses["latent_kl"] = (kl * live).sum() / live.sum().clamp_min(1)
                # Include the first token by prepending a dummy time step.
                pad = (0, 0, 0, 0, 1, 0)
                stats, mask = summaries(nn.functional.pad(y, pad), nn.functional.pad(known, pad), t)
                diff = (self.plan(self.style(posterior)) - stats[:, 0]).square()
                losses["style"] = (diff * mask[:, 0]).sum() / mask[:, 0].sum().clamp_min(1)
        text = None
        if self.stage == 4:
            # h: [B,T,H]。text 是送往冻结 LM Head 的状态，不在这里物化全词表 logits。
            h = self.trunk(tokens, valid, memories)
            text, a, u = self.plan_step(h, z, None if memories is None else memories[1])
            base = self.reference(tokens, valid) if retention else None
            ce, kl = text_losses(self.lm, text, tokens, targets, base)
            losses.update(text=ce, retain=kl)
            if self.mode == "text":
                return losses, (text, None, None)
        else:
            a = (
                x
                if memories is None
                else x + self.local_reader(x, memories) + self.style(z)[:, None]
            )
            u = self.mask_plan(self.plan(a))

        # h[t] 先决定第 t+1 步的韵律倾向和选字，再读取该步拼音细化，不得反向跨越时间。
        # Inputs up to t -> plan for t+1 -> refinement using t+1's actual reading.
        pred = self.refine(a[:, :-1], u[:, :-1], ph[:, 1:])
        losses.update(feature_loss(pred, y[:, 1:], known[:, 1:]))
        # A BPE token may start with punctuation or whitespace.
        spoken = ph[:, 1:, :, 2] != 0
        first = spoken.long().argmax(-1)
        bi, ti = torch.where(spoken.any(-1))
        ci = first[bi, ti]
        plan = feature_loss(u[bi, ti], y[bi, ti + 1, ci], known[bi, ti + 1, ci])
        losses["plan"] = sum(plan.values())
        return losses, (text, pred, u)
