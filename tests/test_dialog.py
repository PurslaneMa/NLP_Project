import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from prosody.data import collate
from prosody.factory import build, config
from prosody.generate import generate, feedback
from prosody.objectives import text_losses, multiscale_loss


class Dialog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.m = build(config("configs/tiny.json"), 4).eval()

    @torch.no_grad()
    def test_blank_is_identity(self):
        m = self.m
        b = collate([([1, 2, 3], [None, None, []])])
        base = m.trunk(b[0], b[1], None)
        loss, out = m(b, retention=True)
        torch.testing.assert_close(out[0], base, rtol=0, atol=0)
        self.assertEqual(float(loss["latent_kl"]), 0)
        self.assertEqual(float(loss["scales"]), 0)
        self.assertFalse(b[5][0, 1])
        self.assertTrue(b[5][0, 2])
        torch.testing.assert_close(loss["text"], text_losses(m.lm, base, b[0], b[5])[0])
        b[4][0, 2, 0, 1] = True
        _, mem, _ = m.prepare(b[2], b[3], b[4], b[1], 4)
        self.assertEqual(mem[1].tolist(), [[False, False, True]])

    @torch.no_grad()
    def test_skip_inside_mixed_batch(self):
        m = self.m
        x = torch.randn(2, 6, m.cfg["dim"])
        mask = torch.tensor([[0, 1, 0, 1, 1, 0], [1, 0, 1, 0, 0, 1]], dtype=torch.bool)
        y = torch.zeros(2, 6, 1, 7)
        known = mask[..., None, None].expand_as(y)
        full, fore = m.memory(x, mask)
        packed = x[mask].view(2, 3, -1)
        live = torch.ones(2, 3, dtype=torch.bool)
        ref, f = m.memory(packed, live)
        torch.testing.assert_close(
            multiscale_loss(fore, y, known, mask),
            multiscale_loss(f, y[:, :3], torch.ones_like(y[:, :3], dtype=torch.bool), live),
        )
        cache = {}
        for i in range(6):
            step, _ = m.memory(x[:, i : i + 1], mask[:, i : i + 1], cache)
            for a, b in zip(step, full):
                torch.testing.assert_close(a, b[:, i : i + 1], atol=1e-5, rtol=1e-5)
        for a, b in zip(full, ref):
            torch.testing.assert_close(a[mask], b.flatten(0, 1))
            self.assertEqual(int(a[~mask].count_nonzero()), 0)

    @torch.no_grad()
    def test_prefill_and_feedback(self):
        m = self.m
        tok = SimpleNamespace(encode=lambda *a, **kw: SimpleNamespace(ids=[11, 12, 13]))
        prompt = "历史消息"
        from prosody.phonetics import readings, ids

        with (
            patch("prosody.generate.readings", wraps=readings) as g2p,
            patch("prosody.generate.sample", side_effect=[(14, "我"), (15, "。")]) as draw,
        ):
            out = generate(m, tok, prompt, steps=2)
        self.assertEqual(out["reply"], "我。")
        self.assertEqual(out["generated"][1]["prosody"], [None])
        self.assertEqual([a.args[0] for a in g2p.call_args_list], ["我", "我。"])
        data = [None] * 3 + [[(ids(readings("我")[0]), [0] * 7)], []]
        b = collate([([11, 12, 13, 14, 15], data)])
        history = feedback(m, b, torch.zeros(1, m.cfg["latent"]))
        self.assertEqual(history[1].any((-1, -2)).tolist(), [[False] * 3 + [True, False]])
        h = m(b, history=history)[1][0]
        for i, call in enumerate(draw.call_args_list):
            torch.testing.assert_close(
                call.args[0], m.lm.lm_head(h)[0, 2 + i], atol=1e-5, rtol=1e-5
            )

    @torch.no_grad()
    def test_real_tokenizer_dialog(self):
        import os
        from tokenizers import Tokenizer
        from prosody.data import Dataset
        from prosody.phonetics import align

        path = os.getenv("QWEN_TOKENIZER")
        if not path:
            self.skipTest("set QWEN_TOKENIZER")
        tok = Tokenizer.from_file(path)
        ds = Dataset("examples/sample.jsonl", tok, include_prompt=True)
        row = ds.rows[0]
        row["prompt"] = "用户：今天心情怎么样？\n助手："
        prefix = tok.encode(row["prompt"], add_special_tokens=False).ids
        reply, _ = align(tok, row["text"])
        batch = collate([ds[0]])
        self.assertEqual(batch[0][0].tolist(), prefix + reply)
        self.assertFalse(batch[4][:, : len(prefix)].any())
        self.assertFalse(batch[2][:, : len(prefix)].any())
        self.assertEqual(batch[5][0].tolist(), [False] * len(prefix) + [True] * len(reply))
        self.assertEqual(int(batch[5][:, 1:].sum()), len(reply))
