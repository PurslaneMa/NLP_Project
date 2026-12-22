import json
from pathlib import Path

import torch

from .system import SpeechModel


def config(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def build(cfg, stage, base=None, vocab=128, device="cpu", adapters=True):
    lm = None
    if stage in (1, 4):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        if base:
            dtype = (
                torch.bfloat16
                if str(device).startswith("cuda") and torch.cuda.is_bf16_supported()
                else torch.float32
            )
            lm = Qwen3ForCausalLM.from_pretrained(base, local_files_only=True, dtype=dtype)
        else:
            # A real Qwen3 decoder. Random weights are only for software tests.
            lm = Qwen3ForCausalLM(
                Qwen3Config(
                    vocab_size=vocab,
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=4,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=16,
                    tie_word_embeddings=True,
                    eos_token_id=None,
                    max_position_embeddings=512,
                    attention_dropout=0.0,
                )
            )
    model = SpeechModel(cfg, lm).to(device)
    model.configure(stage, adapters)
    return model


def total(losses, cfg):
    return sum(cfg["weights"].get(name, 1.0) * loss for name, loss in losses.items())
