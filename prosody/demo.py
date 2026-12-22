"""One-command smoke sequence. No network, downloads or GPU required."""

import argparse
import json
from pathlib import Path

from .train import main, options


def exercise():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", required=True)
    cli.add_argument("--tokenizer", default="assets/tokenizer.json")
    args = cli.parse_args()
    root = Path(args.out)

    def go(stage, folder, *extra):
        cmd = [
            "--stage",
            str(stage),
            "--tiny",
            "--out",
            str(root / folder),
            "--tokenizer",
            args.tokenizer,
            *map(str, extra),
        ]
        main(options(cmd))

    go(1, "probe", "--probe-target", "next")
    go(2, "encoder")
    go(3, "memory", "--warm-start", root / "encoder/last.pt")
    go(4, "fusion", "--warm-start", root / "memory/last.pt", "--no-lora")
    go(4, "joint", "--warm-start", root / "fusion/last.pt", "--checkpointing", "--retain")
    go(
        4,
        "joint",
        "--resume",
        root / "joint/last.pt",
        "--epochs",
        2,
        "--history",
        "predicted",
        "--replay",
        "examples/sample.jsonl",
    )
    go(
        4,
        "decode",
        "--warm-start",
        root / "joint/last.pt",
        "--generate-only",
        "--prompt",
        "我今天",
        "--steps",
        3,
        "--sample-z",
    )
    result = json.loads((root / "decode/generation.json").read_text(encoding="utf8"))
    assert len(result["generated"]) == 3
    print("Stages 1-4, warm start, resume, feedback and generation OK")


if __name__ == "__main__":
    exercise()
