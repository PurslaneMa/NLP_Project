"""Mandarin reading and Qwen byte-level BPE alignment."""
import codecs
import re
from functools import lru_cache
from pypinyin import Style, lazy_pinyin

INITIALS = "zh ch sh b p m f d t n l g k h j q x r z c s y w".split()
FINALS = "a o e ê i u ü ai ei ao ou an en ang eng ong ia ie iao iu ian in iang ing iong ua uo uai ui uan un uang ueng üe üan ün ue er m n ng hm hng".split()
# 0 padding, 1 unknown, 2 explicit zero initial
I = {v: i+2 for i, v in enumerate([""] + INITIALS)}
F = {v: i+2 for i, v in enumerate(FINALS)}


def split(reading):
    if not reading or not re.fullmatch("[a-züê]+[1-5]", reading):
        return None
    base = reading[:-1]
    ini = next((i for i in INITIALS if base.startswith(i) and len(base)>len(i)), "")
    return ini, base[len(ini):], int(reading[-1])


def ids(parts):
    if parts is None:
        return [0, 0, 0]
    i, f, t = parts
    return [I.get(i, 1), F.get(f, 1), t]


@lru_cache(maxsize=4096)
def readings(text):
    raw = lazy_pinyin(text, style=Style.TONE3, neutral_tone_with_five=True,
                      errors=lambda segment: list(segment))
    if len(raw) != len(text):
        raise ValueError("G2P alignment failed")
    return tuple(split(v.replace("v", "ü")) for v in raw)


def byte_map():
    # Invert the reversible ByteLevel alphabet. Never re-tokenize a sampled prefix.
    plain = list(range(33,127)) + list(range(161,173)) + list(range(174,256))
    other = [i for i in range(256) if i not in plain]
    return {**{chr(i): i for i in plain}, **{chr(i+256): v for i,v in enumerate(other)}}


BYTE = byte_map()


def stream(tokenizer, token_ids):
    decoder = codecs.getincrementaldecoder("utf-8")()
    for tid in token_ids:
        if not 0 <= tid < tokenizer.get_vocab_size(False):
            raise ValueError("Pass raw text tokens without special tokens")
        token = tokenizer.id_to_token(tid)
        chunk = decoder.decode(bytes(BYTE[c] for c in token))
        yield chunk
    decoder.decode(b"", final=True)


def align(tokenizer, text):
    ts = tokenizer.encode(text, add_special_tokens=False).ids
    chunks = list(stream(tokenizer, ts))
    if "".join(chunks) != text:
        raise ValueError("Tokenizer changed source text")
    return ts, chunks
