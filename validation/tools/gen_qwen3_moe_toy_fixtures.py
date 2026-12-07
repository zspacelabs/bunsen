#!/usr/bin/env python3
"""Generate the Qwen3 MoE toy-model fixtures.

Run once; commit the outputs. Regenerating is not part of CI.

    python3 -m venv /tmp/pkvenv
    /tmp/pkvenv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
    /tmp/pkvenv/bin/pip install transformers safetensors
    /tmp/pkvenv/bin/python -I validation/tools/gen_qwen3_moe_toy_fixtures.py

Pinned versions used to produce the committed fixture:
    transformers 5.19.0, torch 2.14.1+cpu, safetensors 0.8.0

Two tiny `Qwen3MoeForCausalLM`s -- `transformers`' own implementation -- with seeded
random weights, run on the CPU in float64 and stored as float32. Each makes the MoE
features bind:

- three layers, the middle one in `mlp_only_layers`, so sparse and dense layers both
  occur;
- eight experts, two chosen per token, over 24 tokens: more rows than a decode step, so a
  forward over the prompt runs the prefill's dispatch and a cached decode the decode's;
- `norm_topk_prob` on (`toy_moe`, as every published Qwen3 MoE has) and off
  (`toy_moe_unnormalized`);
- the experts **one tensor per expert**, as `save_pretrained` writes them and as the
  published checkpoints store them (`mlp.experts.{e}.{gate,up,down}_proj.weight`), so
  the loader's stacking is under test. `transformers` holds them packed
  (`gate_up_proj` `[E, 2I, d]`, `down_proj` `[E, d, I]`) and unpacks them on save; this
  script unpacks them the same way.

The experts run `transformers`' eager loop (`_experts_implementation = "eager"`): its
default grouped-matmul kernel refuses float64.

The router computes its softmax in float32 whatever the model's dtype (`transformers`'
`Qwen3MoeTopKRouter`), so the chosen experts are float32's. Every token's k-th and
(k+1)-th router logits are at least `MIN_LOGIT_GAP` apart, checked here (the softmax
keeps their order), so a float32 implementation chooses the same experts.

`toy_moe` has a tied head, `toy_moe_unnormalized` a head of its own.

Outputs, under `crates/public/bunsen/testdata/qwen3/`:

`toy_moe.safetensors`
    - `model.*`: the toy's weights under their checkpoint names, the experts per expert.
    - `lm_head.weight`: NOT the tied head but random values, as a checkpoint may carry a
      copy of it. `transformers` does not read it under `tie_word_embeddings`; a loader
      that did would not reproduce `io.logits`.
    - `io.*`: `input_ids` `[1, 24]`; the outputs of `transformers`' forward over them:
      - `layer0`, the first decoder layer's output (a sparse layer);
      - `moe0_in` and `moe0`, that layer's MoE block input (after its norm) and
        output, before the residual;
      - `layer1`, the dense layer's output;
      - `hidden` (after the final norm) and `logits`.
`toy_moe.config.json`
    The toy's `config.json`, as `save_pretrained` writes it.
`toy_moe_unnormalized.safetensors`, `toy_moe_unnormalized.config.json`
    The same for the second toy: `lm_head.weight` is its head, which `io.logits` are
    computed through.
"""

import pathlib
import sys

import numpy as np
import torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from toy_fixture import (  # noqa: E402
    TESTDATA, Capture, build, fan_in, io_tensors, shapes, weights, write, write_config_json
)

OUT = TESTDATA / "qwen3"

CONFIG = dict(
    hidden_size=24,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    intermediate_size=48,
    moe_intermediate_size=16,
    num_experts=8,
    num_experts_per_tok=2,
    num_hidden_layers=3,
    mlp_only_layers=[1],
    decoder_sparse_step=1,
    norm_topk_prob=True,
    vocab_size=50,
    rms_norm_eps=1e-6,
    rope_theta=10000.0,
    hidden_act="silu",
    attention_bias=False,
    tie_word_embeddings=True,
    max_position_embeddings=512,
    use_sliding_window=False,
)

TOYS = [
    ("toy_moe", dict(CONFIG)),
    ("toy_moe_unnormalized", dict(CONFIG, norm_topk_prob=False, tie_word_embeddings=False)),
]

INPUT_IDS = [(7 * i + 3) % 50 for i in range(24)]

# The least gap between a token's k-th and (k+1)-th router logits. The softmax keeps
# their order, so a float32 implementation picks the same experts unless its logits
# err by more than this.
MIN_LOGIT_GAP = 1e-2

SPARSE = [0, 2]


@torch.no_grad()
def init(model: torch.nn.Module) -> None:
    """Seeded random parameters, in `named_parameters` order, one draw each: the norms'
    gains `1 + 0.2 * N(0, 1)`, the packed experts `N(0, 1) / sqrt(fan_in)` over their own
    input (the last axis), the router `3 N(0, 1) / sqrt(d)` (so the routing is decisive),
    the rest `N(0, 1) / sqrt(fan_in)`."""
    for name, p in model.named_parameters():
        if name.endswith("norm.weight"):
            p.copy_(1.0 + 0.2 * torch.randn_like(p))
        elif name.endswith(("experts.gate_up_proj", "experts.down_proj")):
            p.copy_(torch.randn_like(p) / np.sqrt(p.shape[-1]))
        elif name.endswith("mlp.gate.weight"):
            p.copy_(3.0 * torch.randn_like(p) / np.sqrt(p.shape[-1]))
        else:
            p.copy_(torch.randn_like(p) / np.sqrt(fan_in(p)))


def per_expert(tensors: dict, intermediate: int) -> dict:
    """The packed experts unpacked as `save_pretrained` writes them: expert `e`'s
    `gate_proj` the first `I` rows of `gate_up_proj[e]`, its `up_proj` the rest, its
    `down_proj` `down_proj[e]`."""
    out = {}
    for name, t in tensors.items():
        if name.endswith("experts.gate_up_proj"):
            base = name[: -len("gate_up_proj")]
            for e in range(t.shape[0]):
                out[f"{base}{e}.gate_proj.weight"] = t[e, :intermediate].contiguous()
                out[f"{base}{e}.up_proj.weight"] = t[e, intermediate:].contiguous()
        elif name.endswith("experts.down_proj"):
            base = name[: -len("down_proj")]
            for e in range(t.shape[0]):
                out[f"{base}{e}.down_proj.weight"] = t[e].contiguous()
        else:
            out[name] = t
    return out


def check_margins(name: str, logits: dict, k: int) -> None:
    """Every token's k-th and (k+1)-th router logits at least `MIN_LOGIT_GAP` apart."""
    for layer, values in logits.items():
        top = torch.topk(values, k + 1, dim=-1).values
        gap = (top[:, k - 1] - top[:, k]).min().item()
        assert gap >= MIN_LOGIT_GAP, f"{name} layer {layer}: a router logit gap of {gap:.2e}"
        print(f"  {name} layer {layer}: least router logit gap {gap:.4f}")


def write_toy(name: str, overrides: dict) -> None:
    config = Qwen3MoeConfig(**overrides)
    config._attn_implementation = "eager"
    # The experts' loop as written (`Qwen3MoeExperts.forward`), not the grouped-matmul
    # kernel `transformers` dispatches to by default, which refuses float64.
    config._experts_implementation = "eager"
    model = build(lambda: Qwen3MoeForCausalLM(config), seed=3041)
    init(model)
    tied = overrides["tie_word_embeddings"]
    if tied:
        model.tie_weights()
        assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    else:
        assert model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr()

    layers = model.model.layers
    capture = Capture()
    capture.output("layer0", layers[0])
    capture.input("moe0_in", layers[0].mlp)
    capture.output("moe0", layers[0].mlp)
    capture.output("layer1", layers[1])
    for i in SPARSE:
        capture.output(f"router{i}", layers[i].mlp.gate)

    input_ids = torch.tensor([INPUT_IDS])
    with torch.no_grad():
        hidden = model.model(input_ids=input_ids).last_hidden_state
        logits = model(input_ids=input_ids).logits

    check_margins(name, {i: capture.values[f"router{i}"] for i in SPARSE}, overrides["num_experts_per_tok"])
    io = {
        "input_ids": input_ids.to(torch.float64),
        "layer0": capture.values["layer0"],
        "moe0_in": capture.values["moe0_in"],
        "moe0": capture.values["moe0"],
        "layer1": capture.values["layer1"],
        "hidden": hidden,
        "logits": logits,
    }
    tensors = per_expert(weights(model, drop=["lm_head.weight"] if tied else []), overrides["moe_intermediate_size"])
    extra = {}
    if tied:
        generator = torch.Generator().manual_seed(99)
        extra["lm_head.weight"] = torch.randn(overrides["vocab_size"], overrides["hidden_size"], generator=generator)
    write(OUT / f"{name}.safetensors", tensors, extra, io_tensors(io))
    write_config_json(OUT / f"{name}.config.json", config, ["Qwen3MoeForCausalLM"])
    print("wrote", name, shapes(io))


def main() -> None:
    for toy in TOYS:
        write_toy(*toy)


if __name__ == "__main__":
    main()
