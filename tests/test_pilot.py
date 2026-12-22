import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET
from prosody.pilot import options, run, FOLLOWUP
from prosody.pilot_probe import groups
from prosody.robustness import pairs


class Pilot(unittest.TestCase):
    def test_unseen_excludes_inside_tokens(self):
        m = groups([("银行", [9], [(0, "行", (0, 0, 1))])], [("银", None), ("山", None)])
        self.assertEqual(m["unseen"], [False, True])

    def test_all_noise_has_suffix(self):
        for r in pairs():
            self.assertTrue(FOLLOWUP[r["clean"]].strip("。"))

    @unittest.skipUnless(os.getenv("QWEN_TOKENIZER"), "needs Qwen tokenizer")
    def test_cpu_pipeline(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "tiny"
            a = options(
                [
                    "--tiny",
                    "--tokenizer",
                    os.environ["QWEN_TOKENIZER"],
                    "--out",
                    str(path),
                    "--batch",
                    "2",
                    "--length",
                    "24",
                    "--steps",
                    "4",
                    "--updates",
                    "2",
                    "--epochs",
                    "2",
                ]
            )
            run(a)
            r = json.loads((path / "run.json").read_text(encoding="utf8"))
            self.assertEqual(len(r["baseline"]["typos"]), 3)
            self.assertEqual(r["probe"]["layers"], 5)
            self.assertGreater(r["phonetic"]["tone_grad"], 0)
            self.assertIsNone(r["resources"]["peak_allocated_gib"])
            self.assertTrue((path / "phonetic.pt").is_file())
            ET.parse(path / "layers.svg")
            with (path / "layers.csv").open(encoding="utf8") as f:
                self.assertEqual(
                    len([row for row in csv.DictReader(f) if row["group"] == "all"]), 15
                )
            with self.assertRaises(FileExistsError):
                run(a)
