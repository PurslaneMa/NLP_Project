"""Package text-only supervision separately from measured speech features."""

import argparse
import hashlib
import json
from pathlib import Path
from .data import validate
from .phonetics import readings


def export(path):
    n = with_focus = with_break = 0
    dest = path.with_suffix(".aligned.jsonl")
    with path.open(encoding="utf8") as src, dest.open("x", encoding="utf8") as dst:
        for line in src:
            raw = json.loads(line)
            s = raw["text"]
            uid = hashlib.sha256(s.encode()).hexdigest()[:24]
            b = raw["boundary"]
            scores = raw["pause_boundary_score"]
            assert len(b) == len(scores) == len(raw["confidence"]) == len(s)
            assert all(s[f["start"] : f["end"]] == f["text"] for f in raw["focus_candidates"])
            # No acoustic target is constructed from text. Keep estimates in a sidecar.
            py = readings(s)
            row = {
                "id": "text-" + uid,
                "text": s,
                "local": {
                    "pinyin": [v[0]+v[1] if v else None for v in py],
                    "initial": [v[0] if v else None for v in py],
                    "final": [v[1] if v else None for v in py],
                    "tone": [v[2] if v else None for v in py],
                    "word_boundary": None,
                },
                "global": {},
                "metadata": {
                    "source": path.stem,
                    "annotation_method": "text_weak_v1",
                    "group_id": uid,
                },
                "prosody": {"boundary": b, "pause_after": None, "stress": None, "pause_ms": None},
                "weak": {
                    "boundary_confidence": raw["confidence"],
                    "pause_boundary_score": scores,
                    "focus_candidates": raw["focus_candidates"],
                },
            }
            validate(row)
            print(json.dumps(row, ensure_ascii=False), file=dst)
            n += 1
            with_focus += bool(raw["focus_candidates"])
            with_break += any(k in (2, 3) for k in b)
    print(dest, n, with_focus, with_break)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    export(p.parse_args().path)
