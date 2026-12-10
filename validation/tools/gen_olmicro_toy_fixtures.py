#!/usr/bin/env python3
"""Generate the Olmicro toy-model fixtures.

Run once; commit the outputs. Regenerating is not part of CI.

    python3 -m venv /tmp/pkvenv
    /tmp/pkvenv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
    /tmp/pkvenv/bin/pip install transformers safetensors
    /tmp/pkvenv/bin/python -I validation/tools/gen_olmicro_toy_fixtures.py

Pinned versions used to produce the committed fixture:
    transformers 5.19.0, torch 2.14.1+cpu, safetensors 0.8.0, and Olmicro's remote code
    (`configuration_olmicro.py`, `modeling_olmicro.py`) from `allenai/olmicro-275m-base`
    at `REVISION`, fetched by `transformers`' own remote-code loader.

`transformers` has no Olmicro of its own: the published checkpoints carry its code
(`auto_map`), which subclasses upstream's `olmo_hybrid`. Without the `fla` package it
runs its torch fallbacks: the chunked and the recurrent delta rule, its own causal
convolutions and gated norm.

Two tiny `OlmicroForCausalLM`s, with eager attention, seeded random weights, run on the
CPU in float64 and stored as float32. Each makes the architecture's features bind:

- linear-attention (gated DeltaNet) and full-attention layers, every layer peri-norm
  (an RMS norm before and after each sublayer);
- the embedding scaled by `embed_scale` (`√hidden_size`), then RMS-normalized with a
  gain (`embed_norm`);
- the full layers' per-head QK RMS norm, NoPE (no rotary embedding), and an elementwise
  sigmoid gate from a projection of its own (`attn_gate`);
- the DeltaNet's separate `q_proj`, `k_proj`, `v_proj` and their three causal
  convolutions, which bunsen loads joined;
- `toy`: equal attention heads, the default 4:1 pattern over ten layers (two full),
  `linear_allow_neg_eigval` (β · 2), linear key and value heads equal in number;
- `toy_gqa`: four query heads to two key/value heads, linear value heads twice the key
  heads, an irregular `layer_types`, and β unscaled (`linear_allow_neg_eigval: false`);
- 72 input tokens, more than the chunked delta rule's 64, so the reference crosses a
  chunk boundary;
- random norm gains, about one (every Olmicro norm applies its gain as stored).

`transformers` computes some parts in float32 whatever the model's dtype: the norms, the
delta rule (both forms) and the decay `g`. The outputs are float64 everywhere else, so
they hold a float32 implementation to float32's precision.

Outputs, under `crates/public/bunsen/testdata/olmo/`:

`olmicro_toy.safetensors`, `olmicro_toy_gqa.safetensors`
    - `model.*`, `lm_head.weight`: the toy's weights, named as the checkpoints are.
    - `io.*`: `input_ids` `[1, 72]`; the outputs of `transformers`' forward over them:
      - `embed`, the embedding after its scale and norm;
      - `layer0`, the first decoder layer's output (a linear layer);
      - `layer0_core`, that layer's delta-rule output before its gated norm,
        `[1, 72, H_v, d_v]`;
      - `full0_gated`, the first full layer's attention output after its sigmoid gate
        and before `o_proj`, `[1, 72, H * head_dim]`;
      - `full0`, that full layer's output;
      - `hidden` (after the final norm) and `logits`.
`olmicro_toy.config.json`, `olmicro_toy_gqa.config.json`
    The toy's `config.json`, as `save_pretrained` writes it, with the `auto_map` the
    checkpoints carry.

It prints, for each toy, how far `transformers`' own bf16 forward lands from the
float64 logits (the largest absolute difference), the bound the Rust test's
`TRANSFORMERS_BF16_GAP` records.
"""

import pathlib
import sys

import torch
from transformers.dynamic_module_utils import get_class_from_dynamic_module

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from toy_fixture import (  # noqa: E402
    TESTDATA, Capture, build, init_weights, io_tensors, shapes, weights, write,
    write_config_json
)

OUT = TESTDATA / "olmo"

REPO = "allenai/olmicro-275m-base"
REVISION = "04437a6ce781aa9fbd3063f74d372cf7e1999c06"
"""`main` of the 275M's repo, its catalog row's commit."""

AUTO_MAP = {
    "AutoConfig": "configuration_olmicro.OlmicroConfig",
    "AutoModel": "modeling_olmicro.OlmicroModel",
    "AutoModelForCausalLM": "modeling_olmicro.OlmicroForCausalLM",
}

L = "linear_attention"
F = "full_attention"

BASE = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=48,
    num_hidden_layers=10,
    num_attention_heads=4,
    num_key_value_heads=4,
    head_dim=8,
    linear_num_key_heads=4,
    linear_num_value_heads=4,
    linear_key_head_dim=8,
    linear_value_head_dim=16,
    linear_conv_kernel_dim=4,
    linear_allow_neg_eigval=True,
    rms_norm_eps=1e-6,
    embedding_norm_eps=1e-6,
    max_position_embeddings=512,
    pad_token_id=None,
    eos_token_id=1,
    tie_word_embeddings=False,
)

TOYS = [
    ("olmicro_toy", dict(BASE)),
    (
        "olmicro_toy_gqa",
        dict(
            BASE,
            num_hidden_layers=6,
            num_key_value_heads=2,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_allow_neg_eigval=False,
            layer_types=[L, F, L, L, F, L],
        ),
    ),
]

INPUT_IDS = [(7 * i + 3) % 64 for i in range(72)]


def remote(name: str):
    """A class of Olmicro's remote code at `REVISION`."""
    return get_class_from_dynamic_module(name, REPO, revision=REVISION)


def write_toy(name: str, text: dict) -> None:
    config_class = remote(AUTO_MAP["AutoConfig"])
    model_class = remote(AUTO_MAP["AutoModelForCausalLM"])
    config = config_class(**text)
    config._attn_implementation = "eager"
    model = build(lambda: model_class(config), seed=6363)
    init_weights(model)
    lm = model.model
    assert lm.rotary_emb is None

    layer_types = config.layer_types
    first_linear = layer_types.index(L)
    first_full = layer_types.index(F)
    assert first_linear == 0

    capture = Capture()
    capture.output("embed", lm.embed_norm)
    capture.output("layer0", lm.layers[0])
    capture.input("layer0_core", lm.layers[0].linear_attn.o_norm)
    capture.input("full0_gated", lm.layers[first_full].self_attn.o_proj)
    capture.output("full0", lm.layers[first_full])

    input_ids = torch.tensor([INPUT_IDS])
    with torch.no_grad():
        hidden = lm(input_ids=input_ids, use_cache=False).last_hidden_state
        logits = model(input_ids=input_ids, use_cache=False).logits

    t = len(INPUT_IDS)
    core = capture.values["layer0_core"].reshape(
        1, t, config.linear_num_value_heads, config.linear_value_head_dim
    )
    io = {
        "input_ids": input_ids.to(torch.float64),
        "embed": capture.values["embed"],
        "layer0": capture.values["layer0"],
        "layer0_core": core,
        "full0_gated": capture.values["full0_gated"],
        "full0": capture.values["full0"],
        "hidden": hidden,
        "logits": logits,
    }
    write(OUT / f"{name}.safetensors", weights(model), io_tensors(io))
    config.auto_map = AUTO_MAP
    write_config_json(OUT / f"{name}.config.json", config, ["OlmicroForCausalLM"])
    print("wrote", name, shapes(io))

    with torch.no_grad():
        bf16 = model.to(torch.bfloat16)(input_ids=input_ids, use_cache=False).logits
    gap = (bf16.double() - logits).abs().max().item()
    print(f"{name}: transformers' bf16 logits off by {gap:.3f}; |logits| up to "
          f"{logits.abs().max().item():.2f}")


def main() -> None:
    for toy in TOYS:
        write_toy(*toy)


if __name__ == "__main__":
    main()
