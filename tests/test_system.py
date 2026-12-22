import unittest

import torch

from prosody.factory import build, config, total
from prosody.generate import advance, feedback


def sample():
    b, t, c = 2, 8, 2
    tokens = torch.randint(1, 120, (b, t))
    valid = torch.ones_like(tokens, dtype=torch.bool)
    ph = torch.ones(b, t, c, 3, dtype=torch.long)
    y = torch.rand(b, t, c, 7)
    y[..., :3] = torch.randint(0, 3, y[..., :3].shape)
    return tokens, valid, ph, y, torch.ones_like(y, dtype=torch.bool)


class System(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(4)
        cls.cfg = config("configs/tiny.json")
        cls.model = build(cls.cfg, 4)

    def test_all_stages(self):
        for stage in (1, 2, 3, 4):
            m = self.model
            m.configure(stage)
            m.train()
            m.lm.eval()
            m.zero_grad(set_to_none=True)
            m.use_checkpoint = True
            losses, _ = m(sample(), retention=True)
            loss = total(losses, self.cfg)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for p in m.lm.parameters():
                self.assertIsNone(p.grad)
            if stage == 4:
                for p in (
                    m.lora["0_q_proj"].b.weight,
                    m.readers["1"].gate,
                    m.enc.tone.weight,
                    m.plan[-1].weight,
                    m.out[-1].weight,
                ):
                    self.assertGreater(p.grad.abs().sum().item(), 0)
            self.assertFalse(m.lm.model.layers[1].self_attn._forward_hooks)
        m.use_checkpoint = False

    @torch.no_grad()
    def test_future_and_cache(self):
        m = self.model.eval()
        m.configure(4)
        batch = sample()
        z = torch.randn(2, 8)
        full = m(batch, z)[1][0]
        changed = [v.clone() for v in batch]
        changed[0][:, 4:] = 42
        changed[2][:, 4:] = 2
        changed[3][:, 4:] = 0
        torch.testing.assert_close(full[:, :4], m(changed, z)[1][0][:, :4])
        state = {}
        for i in range(8):
            chunk = tuple(v[:, i : i + 1] for v in batch)
            h, _, _ = advance(m, chunk, batch[1][:, : i + 1], z, state)
            torch.testing.assert_close(h, full[:, i : i + 1], rtol=2e-4, atol=2e-5)
        replay = feedback(m, batch, z)
        changed = list(batch)
        changed[3] = batch[3] * 0
        torch.testing.assert_close(replay[0], feedback(m, changed, z)[0])

    def test_text_control(self):
        m = self.model.eval()
        m.configure(4)
        data = sample()
        try:
            m.mode = "text"
            m.adapters = False
            torch.testing.assert_close(m(data)[1][0], m.reference(*data[:2]))
        finally:
            m.mode = "full"
            m.configure(4)

    def test_stage_one_next_is_causal(self):
        m = self.model.eval()
        m.configure(1)
        batch = sample()
        try:
            m.cfg["probe_target"] = "next"
            changed = [x.clone() for x in batch]
            changed[0][:, 1:] = 0
            a = m(batch)[1][0]
            b = m(changed)[1][0]
            self.assertEqual(len(a), 14)
            torch.testing.assert_close(a[0], b[0])
        finally:
            m.cfg.pop("probe_target")
            m.configure(4)

    def test_ablation_inputs(self):
        m = self.model.eval()
        m.configure(4)
        batch = sample()
        for mode, index in [("phonetic", 3), ("prosody", 2)]:
            try:
                m.mode = mode
                changed = list(batch)
                changed[index] = batch[index] * 2 if index == 2 else batch[index] * 0
                torch.testing.assert_close(m(batch)[1][0], m(changed)[1][0])
            finally:
                m.mode = "full"

    def test_checkpoint_matches_gradients(self):
        m = self.model.eval()
        m.configure(4)
        data = sample()
        grads = []
        for ckpt in (False, True):
            m.use_checkpoint = ckpt
            m.zero_grad(set_to_none=True)
            total(m(data)[0], self.cfg).backward()
            grads.append(m.memory.scales[0].seeds.grad.clone())
        self.assertGreater(grads[0].abs().sum().item(), 0)
        torch.testing.assert_close(*grads)
        m.use_checkpoint = False

    def test_window_reductions(self):
        from prosody.objectives import feature_loss, summaries

        y = torch.zeros(1, 4, 1, 7)
        y[0, :, 0, 0] = torch.tensor([2, 1, 0, 2])
        known = torch.ones_like(y, dtype=torch.bool)
        q, mask = summaries(y, known, 2)
        torch.testing.assert_close(q[0, 0, :3], torch.tensor([0.5, 0.5, 0.0]))
        self.assertFalse(mask[0, -1].any())
        pred = torch.randn(1, 4, 1, 16, requires_grad=True)
        loss = sum(feature_loss(pred, y, ~known).values())
        loss.backward()
        self.assertEqual(float(pred.grad.abs().sum()), 0)

    def test_adapter_and_reference(self):
        m = self.model.eval()
        m.configure(4, False)
        self.assertFalse(any(p.requires_grad for p in m.lora.parameters()))
        self.assertTrue(m.readers["1"].gate.requires_grad)
        m.configure(4, True)
        data = sample()
        base = m.reference(*data[:2])
        weight = m.lora["0_v_proj"].b.weight
        with torch.no_grad():
            backup = weight.clone()
            try:
                weight.fill_(0.05)
                _ = m(data)
                torch.testing.assert_close(m.reference(*data[:2]), base)
            finally:
                weight.copy_(backup)

    def test_no_acoustic_labels(self):
        model = self.model.eval()
        model.configure(4)
        try:
            model.observed[3:] = False
            with torch.no_grad():
                _, _, plan = model(sample())[1]
                self.assertEqual(plan[..., 12:].abs().sum().item(), 0)
                batch = sample()
                _, mask = feedback(model, batch, torch.zeros(2, 8))
                self.assertFalse(mask[..., 3:].any())
        finally:
            model.observed.fill_(True)
