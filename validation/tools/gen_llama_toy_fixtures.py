#!/usr/bin/env python3
"""Generate the Llama toy-model fixtures.

Run once; commit the outputs. Regenerating is not part of CI.

    python3 -m venv /tmp/pkvenv
    /tmp/pkvenv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
    /tmp/pkvenv/bin/pip install transformers safetensors
    /tmp/pkvenv/bin/python -I validation/tools/gen_llama_toy_fixtures.py

Pinned versions used to produce the committed fixture:
    transformers 5.19.0, torch 2.14.1+cpu, safetensors 0.8.0

Three tiny `LlamaForCausalLM`s -- `transformers`' own implementation -- with seeded random
weights, run on the CPU in float64 and stored as float32:

- `toy`: Llama 2's shape. Multi-head attention (as many key/value heads as query heads),
  the head width `hidden_size / num_attention_heads`, the default rotary embedding, and a
  head of its own.
- `toy_llama3`: Llama 3.2's shape. Grouped-query attention, a head width set apart from
  `hidden_size / num_attention_heads` (`head_dim`), a tied head, and Llama 3.1's rotary
  scaling (`rope_type: llama3`) over a pretraining context short enough (1024) that the
  toy's four frequencies fall in all three of its bands: two kept, one blended, one
  divided by `factor`.
- `toy_yarn`: `toy_llama3`'s shape under `YaRN` (`rope_type: yarn`, `transformers`' defaults
  for the betas, truncated) instead, a factor of 4 over a context of 2048, so its ramp's
  bounds fall at indices 1 and 3: two frequencies kept, one blended, one divided; and its
  attention factor (`0.1 ln 4 + 1`) scales the rotary tables.

Outputs, under `crates/public/bunsen/testdata/llama/`:

`{toy}.safetensors`
    - `model.*`: the toy's weights under their state-dict names.
    - `lm_head.weight`: `toy`'s head; for the tied `toy_llama3`, NOT the head but random
      values, as a checkpoint may carry a copy of it. `transformers` does not read it
      under `tie_word_embeddings`; a loader that did would not reproduce `io.logits`.
    - `io.*`: `input_ids` `[1, 7]`; the outputs of `transformers`' forward over them:
      `layer0` (the first decoder layer's output), `hidden` (after the final norm) and
      `logits`.
`{toy}.config.json`
    The toy's `config.json`, as `save_pretrained` writes it.
"""

import pathlib
import sys

import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from toy_fixture import (  # noqa: E402
    TESTDATA, Capture, build, init_weights, io_tensors, shapes, weights, write,
    write_config_json
)

OUT = TESTDATA / "llama"

BASE = dict(
    hidden_size=24,
    num_attention_heads=4,
    intermediate_size=48,
    num_hidden_layers=2,
    vocab_size=50,
    hidden_act="silu",
    attention_bias=False,
    mlp_bias=False,
    max_position_embeddings=512,
)

TOYS = {
    "toy": dict(
        num_key_value_heads=4,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        tie_word_embeddings=False,
    ),
    "toy_llama3": dict(
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-5,
        rope_parameters={
            "rope_type": "llama3",
            "rope_theta": 10000.0,
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 1024,
        },
        tie_word_embeddings=True,
        max_position_embeddings=8192,
    ),
    "toy_yarn": dict(
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-5,
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": 10000.0,
            "factor": 4.0,
            "original_max_position_embeddings": 2048,
        },
        tie_word_embeddings=False,
        max_position_embeddings=8192,
    ),
}

INPUT_IDS = [1, 5, 7, 2, 9, 49, 0]


def write_toy(name: str, seed: int) -> None:
    config = LlamaConfig(**{**BASE, **TOYS[name]})
    tied = config.tie_word_embeddings
    model = build(lambda: LlamaForCausalLM(config), seed=seed)
    init_weights(model)
    if tied:
        model.tie_weights()
        assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    else:
        assert model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr()

    rope = config.rope_parameters
    if rope["rope_type"] != "default":
        # Two frequencies kept, one blended, one divided: every band.
        head_dim = config.head_dim
        plain = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
        ratio = (plain / model.model.rotary_emb.inv_freq.to(torch.float64)).tolist()
        kept = sum(round(r, 5) == 1.0 for r in ratio)
        divided = sum(round(r, 5) == rope["factor"] for r in ratio)
        assert (kept, divided) == (2, 1), ratio

    capture = Capture()
    capture.output("layer0", model.model.layers[0])
    input_ids = torch.tensor([INPUT_IDS])
    with torch.no_grad():
        hidden = model.model(input_ids=input_ids).last_hidden_state
        logits = model(input_ids=input_ids).logits

    io = {
        "input_ids": input_ids.to(torch.float64),
        "layer0": capture.values["layer0"],
        "hidden": hidden,
        "logits": logits,
    }
    if tied:
        tensors = weights(model, drop=["lm_head.weight"])
        torch.manual_seed(99)
        tensors["lm_head.weight"] = torch.randn(BASE["vocab_size"], BASE["hidden_size"])
    else:
        tensors = weights(model)
    write(OUT / f"{name}.safetensors", tensors, io_tensors(io))
    write_config_json(OUT / f"{name}.config.json", config, ["LlamaForCausalLM"])
    print("wrote", name, shapes(io))


def main() -> None:
    write_toy("toy", seed=2024)
    write_toy("toy_llama3", seed=3120)
    write_toy("toy_yarn", seed=4096)


if __name__ == "__main__":
    main()
