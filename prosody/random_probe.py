"""Matched randomly initialized Qwen control for the Base pilot."""
import torch
from tokenizers import Tokenizer
from transformers import Qwen3Config, Qwen3ForCausalLM
from .pilot import options, inputs, digest, dump
from .pilot_probe import prepare, probe, plot


def main():
    a = options()
    if a.tiny or a.download:
        raise ValueError("use the local Base tokenizer and config")
    path = inputs(a)
    tok = Tokenizer.from_file(str(path))
    with a.corpus.open(encoding="utf-8-sig") as f:
        train, test, _ = prepare(f, tok, a.seed, a.limit)
    a.out.mkdir(parents=True)
    torch.manual_seed(a.seed)
    cfg = Qwen3Config.from_pretrained(a.base, local_files_only=True)
    lm = Qwen3ForCausalLM(cfg).to(device=a.device, dtype=torch.bfloat16).eval()
    lm.requires_grad_(False)
    result = probe(lm, train, test, a)
    dump(a, "run.json", dict(random_weights=True, args=vars(a), probe=result,
         tokenizer_sha256=digest(path), corpus_sha256=digest(a.corpus)))
    plot(a)
    svg = a.out / "layers.svg"
    svg.write_text(svg.read_text(encoding="utf8").replace("Qwen3-1.7B ·", "随机初始化 Qwen3-1.7B ·"), encoding="utf8")
    print("RANDOM_OK")


if __name__ == "__main__":
    main()
