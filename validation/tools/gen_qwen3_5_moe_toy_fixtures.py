#!/usr/bin/env python3
"""Generate the Qwen3.5 MoE toy-model fixtures.

Run once; commit the outputs. Regenerating is not part of CI.

    python3 -m venv /tmp/pkvenv
    /tmp/pkvenv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
    /tmp/pkvenv/bin/pip install transformers safetensors
    /tmp/pkvenv/bin/python -I validation/tools/gen_qwen3_5_moe_toy_fixtures.py

Pinned versions used to produce the committed fixture:
    transformers 5.19.0, torch 2.14.1+cpu, safetensors 0.8.0

Two tiny `Qwen3_5MoeForConditionalGeneration`s -- `transformers`' own implementation,
with eager attention and the eager experts' loop (its default grouped-matmul kernel
refuses float64) -- with seeded random weights, run on the CPU in float64 and stored as
float32. They are the dense toys of `gen_qwen3_5_toy_fixtures.py` (the same text
geometry, layer patterns, vision tower, inputs and norm initialization) with every
layer's MLP a sparse MoE block, as `Qwen3.5-35B-A3B`'s are:

- eight experts, two chosen per token, over 72 tokens, the router's top-k weights
  renormalized (`Qwen3_5MoeTopKRouter` always does);
- a shared expert, its output scaled by `sigmoid(shared_expert_gate(x))`, added to the
  routed experts';
- the experts **packed**, as the published checkpoint stores the language model's
  (`mlp.experts.gate_up_proj` `[E, 2I, d]`, `mlp.experts.down_proj` `[E, d, I]`), not
  per expert as `save_pretrained` writes them. The checkpoint's multi-token-prediction
  head stores its experts per expert; random stand-ins for some of those are written too
  (`mtp.*`), which a loader must not read.

The router computes its softmax in float32 whatever the model's dtype, so the chosen
experts are float32's. Every token's k-th and (k+1)-th router logits, in every layer,
are at least `MIN_LOGIT_GAP` apart, checked here (the softmax keeps their order), so a
float32 implementation chooses the same experts.

`toy_moe` has a tied head, `toy_moe_untied` a head of its own.

Outputs, under `crates/public/bunsen/testdata/qwen3_5/`:

`toy_moe.safetensors`
    - `model.language_model.*`, `model.visual.*`, `mtp.*`: the toy's weights, the
      language model's experts packed.
    - `lm_head.weight`: NOT the tied head but random values, as a checkpoint may carry a
      copy of it. `transformers` does not read it under `tie_word_embeddings`; a loader
      that did would not reproduce `io.logits`.
    - `io.*`: `input_ids` `[1, 72]`; the outputs of `transformers`' forward over them:
      - `layer0`, the first decoder layer's output (a linear layer);
      - `layer0_core`, that layer's delta-rule output before its gated norm,
        `[1, 72, H_v, d_v]`;
      - `moe0_in` and `moe0`, that layer's MoE block input (after its norm) and output
        (routed and shared experts), before the residual;
      - `full0_gated`, the first full layer's attention output after its sigmoid gate
        and before `o_proj`, `[1, 72, H * head_dim]`;
      - `full0`, that full layer's output;
      - `hidden` (after the final norm) and `logits`.
`toy_moe.config.json`
    The toy's `config.json`, as `save_pretrained` writes it.
`toy_moe_untied.safetensors`, `toy_moe_untied.config.json`
    The same for the untied toy: `lm_head.weight` is its head, which `io.logits` are
    computed through.
"""

import pathlib
import sys

import numpy as np
import torch
from transformers import Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gen_qwen3_5_toy_fixtures import (  # noqa: E402
    INPUT_IDS, TOYS as DENSE_TOYS, VISION, F, L, is_zero_centered, mtp_tensors
)
from toy_fixture import (  # noqa: E402
    TESTDATA, Capture, build, fan_in, io_tensors, shapes, weights, write, write_config_json
)

OUT = TESTDATA / "qwen3_5"

MOE = dict(
    moe_intermediate_size=16,
    shared_expert_intermediate_size=24,
    num_experts=8,
    num_experts_per_tok=2,
)


def moe_text(dense: dict) -> dict:
    """A dense toy's text config with every MLP a sparse MoE block."""
    text = {k: v for k, v in dense.items() if k != "intermediate_size"}
    return dict(text, **MOE)


TOYS = [(name.replace("toy", "toy_moe"), moe_text(text)) for name, text in DENSE_TOYS]

# The least gap between a token's k-th and (k+1)-th router logits. The softmax keeps
# their order, so a float32 implementation picks the same experts unless its logits
# err by more than this.
MIN_LOGIT_GAP = 1e-2

SEED = 3536


@torch.no_grad()
def init(model: torch.nn.Module) -> None:
    """Seeded random parameters, in `named_parameters` order, one draw each: the `1 + w`
    gains `0.2 * N(0, 1)`, the gated norm's `1 + 0.2 * N(0, 1)`, the packed experts
    `N(0, 1) / sqrt(fan_in)` over their own input (the last axis), the router
    `3 N(0, 1) / sqrt(d)` (so the routing is decisive), the rest
    `N(0, 1) / sqrt(fan_in)`."""
    for name, p in model.named_parameters():
        if is_zero_centered(name):
            p.copy_(0.2 * torch.randn_like(p))
        elif name.endswith("linear_attn.norm.weight"):
            p.copy_(1.0 + 0.2 * torch.randn_like(p))
        elif name.endswith(("experts.gate_up_proj", "experts.down_proj")):
            p.copy_(torch.randn_like(p) / np.sqrt(p.shape[-1]))
        elif name.endswith("mlp.gate.weight"):
            p.copy_(3.0 * torch.randn_like(p) / np.sqrt(p.shape[-1]))
        else:
            p.copy_(torch.randn_like(p) / np.sqrt(fan_in(p)))


def mtp_expert_tensors(text: dict, generator: torch.Generator) -> dict:
    """Stand-ins for the multi-token-prediction head's per-expert tensors (two experts'),
    random: the published checkpoint stores that head's experts per expert."""
    d, i = text["hidden_size"], text["moe_intermediate_size"]
    out = {}
    for e in range(2):
        base = f"mtp.layers.0.mlp.experts.{e}"
        out[f"{base}.gate_proj.weight"] = torch.randn(i, d, generator=generator)
        out[f"{base}.up_proj.weight"] = torch.randn(i, d, generator=generator)
        out[f"{base}.down_proj.weight"] = torch.randn(d, i, generator=generator)
    return out


def check_margins(name: str, logits: dict, k: int) -> None:
    """Every token's k-th and (k+1)-th router logits at least `MIN_LOGIT_GAP` apart."""
    for layer, values in logits.items():
        top = torch.topk(values, k + 1, dim=-1).values
        gap = (top[:, k - 1] - top[:, k]).min().item()
        assert gap >= MIN_LOGIT_GAP, f"{name} layer {layer}: a router logit gap of {gap:.2e}"
        print(f"  {name} layer {layer}: least router logit gap {gap:.4f}")


def configure(text: dict) -> Qwen3_5MoeConfig:
    config = Qwen3_5MoeConfig(
        text_config=text, vision_config=VISION, tie_word_embeddings=text["tie_word_embeddings"]
    )
    for c in (config, config.text_config):
        c._attn_implementation = "eager"
        c._experts_implementation = "eager"
    return config


def write_toy(name: str, text: dict) -> None:
    config = configure(text)
    model = build(lambda: Qwen3_5MoeForConditionalGeneration(config), seed=SEED)
    init(model)
    tied = text["tie_word_embeddings"]
    lm = model.model.language_model
    if tied:
        model.tie_weights()
        assert model.lm_head.weight.data_ptr() == lm.embed_tokens.weight.data_ptr()
    else:
        assert model.lm_head.weight.data_ptr() != lm.embed_tokens.weight.data_ptr()

    layer_types = text["layer_types"]
    first_full = layer_types.index(F)
    assert layer_types[0] == L

    capture = Capture()
    capture.output("layer0", lm.layers[0])
    capture.input("layer0_core", lm.layers[0].linear_attn.norm)
    capture.input("moe0_in", lm.layers[0].mlp)
    capture.output("moe0", lm.layers[0].mlp)
    capture.input("full0_gated", lm.layers[first_full].self_attn.o_proj)
    capture.output("full0", lm.layers[first_full])
    for i in range(len(layer_types)):
        capture.output(f"router{i}", lm.layers[i].mlp.gate)

    input_ids = torch.tensor([INPUT_IDS])
    with torch.no_grad():
        hidden = lm(input_ids=input_ids).last_hidden_state
        logits = model(input_ids=input_ids).logits

    check_margins(
        name,
        {i: capture.values[f"router{i}"] for i in range(len(layer_types))},
        text["num_experts_per_tok"],
    )
    t = len(INPUT_IDS)
    core = capture.values["layer0_core"].reshape(1, t, text["linear_num_value_heads"], text["linear_value_head_dim"])
    io = {
        "input_ids": input_ids.to(torch.float64),
        "layer0": capture.values["layer0"],
        "layer0_core": core,
        "moe0_in": capture.values["moe0_in"],
        "moe0": capture.values["moe0"],
        "full0_gated": capture.values["full0_gated"],
        "full0": capture.values["full0"],
        "hidden": hidden,
        "logits": logits,
    }

    generator = torch.Generator().manual_seed(53)
    extra = mtp_tensors(text["hidden_size"], generator)
    extra.update(mtp_expert_tensors(text, generator))
    tensors = weights(model, drop=["lm_head.weight"] if tied else [])
    if tied:
        extra["lm_head.weight"] = torch.randn(text["vocab_size"], text["hidden_size"], generator=generator)
    write(OUT / f"{name}.safetensors", tensors, extra, io_tensors(io))
    write_config_json(OUT / f"{name}.config.json", config, ["Qwen3_5MoeForConditionalGeneration"])
    print("wrote", name, shapes(io))


def main() -> None:
    for toy in TOYS:
        write_toy(*toy)


if __name__ == "__main__":
    main()
