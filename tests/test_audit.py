"""Regression cases from the pre-training review."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from prosody.data import check, validate
from prosody.factory import build, config
from prosody.train import run_epoch, load_weights


def batch(t=4, c=1):
    ph = torch.ones(1, t, c, 3, dtype=torch.long)
    y = torch.ones(1, t, c, 7)
    return (
        torch.ones(1, t, dtype=torch.long),
        torch.ones(1, t, dtype=torch.bool),
        ph,
        y,
        torch.ones_like(y, dtype=torch.bool),
    )


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(10)
        cls.model = build(config("configs/tiny.json"), 4)

    def test_probe_single_token(self):
        self.model.configure(1)
        losses, _ = self.model(batch(1, 2))
        self.assertGreater(losses["stress"].item(), 0)

    def test_long_space_token(self):
        self.model.configure(4)
        sample = batch(2, 64)
        sample[2][:, :, 1:] = 0
        sample[4][:, :, 1:] = False
        self.assertTrue(torch.isfinite(self.model(sample)[0]["text"]))

    def test_untrained_validation_channels(self):
        m = self.model.eval()
        m.configure(4)
        try:
            m.observed[3:] = False
            data = batch()
            other = batch()
            other[3][..., 3:] = 100
            with torch.no_grad():
                a, h = m(data)
                b, h2 = m(other)
            torch.testing.assert_close(h[0], h2[0], atol=1e-7, rtol=0)
            self.assertEqual(float(a["pitch"]), 0)
            torch.testing.assert_close(a, b)
        finally:
            m.observed.fill_(True)

    def test_no_label_update(self):
        m = self.model
        m.configure(1)
        args = SimpleNamespace(
            max_tokens=20, device="cpu", bf16=False, history="gold", retain=False, stage=1
        )
        sample = batch()
        sample[4].zero_()
        before = m.probe.weight.detach().clone()
        optim = torch.optim.AdamW(m.probe.parameters(), lr=0.1)
        with self.assertRaisesRegex(ValueError, "supervision"):
            run_epoch(m, [sample], optim, args, [], 0)
        torch.testing.assert_close(m.probe.weight, before, atol=0, rtol=0)

    def test_bad_reading(self):
        row = json.loads(Path("examples/sample.jsonl").read_text(encoding="utf-8-sig"))
        row["local"]["initial"][1] = ""
        row["local"]["final"][1] = "jin"
        with self.assertRaises(ValueError):
            validate(row)

    def test_punctuation_overlap(self):
        row = json.loads(Path("examples/sample.jsonl").read_text(encoding="utf-8-sig"))
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp) / "train", Path(temp) / "valid"
            a.write_text(json.dumps(row), encoding="utf8")
            row["text"] = row["text"][:-1] + "。"
            row["id"] = "different"
            row["metadata"]["group_id"] = "new"
            b.write_text(json.dumps(row), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "overlap"):
                check([a, b])

    def test_partial_transfer(self):
        self.model.configure(4)
        with self.assertRaisesRegex(ValueError, "missing"):
            load_weights(self.model, dict(stage=3, weights={}))

    def test_empty_split(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "valid"
            path.write_text("")
            with self.assertRaisesRegex(ValueError, "empty"):
                check(["examples/sample.jsonl", path])

    def test_stage4_metrics_ignore_final_boundary(self):
        m = self.model
        m.configure(4)
        args = SimpleNamespace(
            max_tokens=20, device="cpu", bf16=False, history="gold", retain=False, stage=4
        )
        data = batch()
        data[4][..., 1:3] = False
        data[4][:, -1, :, 1:3] = True
        report = run_epoch(m, [data], None, args, [], 0)
        self.assertNotIn("boundary_macro_f1", report)
        self.assertNotIn("pause_after_macro_f1", report)

    def test_plan_targets_first_spoken_character(self):
        from prosody.objectives import feature_loss

        m = self.model.eval()
        m.configure(2)
        data = batch(t=2, c=2)
        data[2][:, 1, 0] = 0
        data[4][:, 1, 0] = False
        losses, (_, _, plan) = m(data)
        expected = feature_loss(plan[:, 0], data[3][:, 1, 1], data[4][:, 1, 1])
        self.assertGreater(float(losses["plan"].detach()), 0)
        torch.testing.assert_close(losses["plan"], sum(expected.values()))

    def test_unlabeled_history_and_stream(self):
        from prosody.generate import advance

        m = self.model.eval()
        m.configure(4)
        data = batch(t=6, c=3)
        data[1][0, 4:] = False
        data[4].zero_()
        with torch.no_grad():
            full = m(data)[1][0]
            state = {}
            z = torch.zeros(1, 8)
            for i in range(4):
                step = tuple(x[:, i : i + 1] for x in data)
                h, _, _ = advance(m, step, data[1][:, : i + 1], z, state)
                torch.testing.assert_close(full[:, i : i + 1], h, rtol=2e-4, atol=2e-5)
