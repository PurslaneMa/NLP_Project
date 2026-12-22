"""按 local.tone 标出发音位置，统计每个通道的有效覆盖。"""

import argparse
from collections import Counter

from .data import CAT, REAL, array, records


def coverage(path):
    total = speech = audio = 0
    present, labeled, sources = Counter(), Counter(), Counter()
    for row in records(path):
        total += 1
        meta = row["metadata"]
        sources[meta.get("annotation_method", "unknown")] += 1
        audio += bool(meta.get("audio_path"))
        indices = [i for i, v in enumerate(row["local"]["tone"]) if v is not None]
        speech += len(indices)
        for key in [*CAT, *REAL]:
            raw = array(row["prosody"], key, len(row["text"]))
            count = sum(raw[i] is not None for i in indices)
            present[key] += count
            labeled[key] += count > 0
    return total, speech, audio, sources, present, labeled


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+")
    for path in parser.parse_args().files:
        total, speech, audio, sources, present, labeled = coverage(path)
        print(path, "样本", total, "带音频路径", audio, "标注方式", dict(sources))
        for key in [*CAT, *REAL]:
            pct = f"{present[key] / speech:.1%}" if speech else "无本调标注"
            print(
                f"{key:14} 有值音节 {present[key]}/{speech} ({pct})  涉及样本 {labeled[key]}/{total}"
            )
