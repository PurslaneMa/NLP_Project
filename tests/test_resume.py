import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

import torch

from prosody.train import main, options


@unittest.skipUnless(os.environ.get("QWEN_TOKENIZER"), "set QWEN_TOKENIZER")
class ResumeTest(unittest.TestCase):
    def test_epoch_resume_matches_and_detects_data_change(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "sample.jsonl"
            row = json.loads(Path("examples/sample.jsonl").read_text(encoding="utf-8-sig"))

            def write_rows(label):
                row["prosody"]["stress"][0] = label
                data.write_text(
                    "".join(json.dumps(dict(row, id=str(i))) + "\n" for i in range(2)),
                    encoding="utf8",
                )

            write_rows(0)

            def run(name, epochs, resume=False):
                dest = root / name
                cmd = [
                    "--tiny",
                    "--stage",
                    "3",
                    "--epochs",
                    str(epochs),
                    "--train",
                    str(data),
                    "--out",
                    str(dest),
                    "--tokenizer",
                    os.environ["QWEN_TOKENIZER"],
                ]
                if resume:
                    cmd += ["--resume", str(dest / "last.pt")]
                with contextlib.redirect_stdout(io.StringIO()):
                    main(options(cmd))
                return torch.load(dest / "last.pt", weights_only=True)

            straight = run("straight", 2)
            run("resume", 1)
            restored = run("resume", 2, True)
            for name, value in straight["weights"].items():
                torch.testing.assert_close(value, restored["weights"][name], rtol=0, atol=0)
            write_rows(2)
            with self.assertRaisesRegex(ValueError, "dataset"):
                run("resume", 3, True)
