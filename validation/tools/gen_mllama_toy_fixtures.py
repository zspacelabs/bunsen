#!/usr/bin/env python3
"""Generate the Mllama (Llama 3.2 Vision) toy-model fixture.

Run once; commit the outputs. Regenerating is not part of CI.

    python3 -m venv /tmp/pkvenv
    /tmp/pkvenv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
    /tmp/pkvenv/bin/pip install transformers safetensors
    /tmp/pkvenv/bin/python -I validation/tools/gen_mllama_toy_fixtures.py

Pinned versions used to produce the committed fixture:
    transformers 5.19.0, torch 2.14.1+cpu, safetensors 0.8.0

A tiny `MllamaForConditionalGeneration` -- `transformers`' own implementation -- with seeded
random weights (its `tanh` gates too, which start at 0 or pi/4), run on the CPU in float64
and stored as float32, eager attention:

- the vision encoder: 28-pixel tiles of 14-pixel patches (4 patches and a class token, 5
  tokens, padded to 8), up to 4 tiles in the 8 arrangements, 4 local layers and 2 gated
  global ones, the outputs of local layers 1 and 3 concatenated with the last (48 wide);
- the text decoder: 5 layers, layers 1 and 3 gated cross-attention layers over the projected
  image tokens, grouped-query heads, Llama 3.1's rotary scaling; an embedding of the vocab
  and 8 more rows, the image token (64) among them.

Two prompts, one image each: prompt 0's image is 1 x 2 tiles and comes after three text
tokens (which see no tile: they attend every image token, and their cross layers'
feed-forward is dropped); prompt 1's is 2 x 2 tiles and comes first.

Outputs, under `crates/public/bunsen/testdata/mllama/`:

`toy.safetensors`
    - the toy's weights under the checkpoint's names (the Hub's layout:
      `vision_model.*`, `multi_modal_projector.*`, `language_model.model.*`,
      `language_model.lm_head.weight`).
    - `io.*`: `input_ids` `[2, 8]`; `pixel_values` `[2, 1, 4, 3, 28, 28]`;
      `aspect_ratio_ids` `[2, 1]`; `aspect_ratio_mask` `[2, 1, 4]`; `cross_attention_mask`
      `[2, 8, 1, 4]` (the processor's); and `transformers`' outputs: `vision` (the vision
      model's `[2, 1, 4, 5, 48]`), `cross_states` (projected, `[8, 5, 24]`), `layer1` (the
      first cross-attention layer's output), `hidden` (after the final norm), `logits`,
      and `text_logits`, the prompts' logits with no image (the cross layers skipped).
`toy.config.json`
    The toy's `config.json`, as `save_pretrained` writes it.
"""

import pathlib
import sys

import torch
from transformers import MllamaConfig, MllamaForConditionalGeneration
from transformers.models.mllama.processing_mllama import (
    convert_sparse_cross_attention_mask_to_dense,
    get_cross_attention_token_mask,
)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from toy_fixture import (  # noqa: E402
    TESTDATA, Capture, build, init_weights, io_tensors, shapes, weights, write,
    write_config_json
)

OUT = TESTDATA / "mllama"

IMAGE_TOKEN = 64

VISION = dict(
    hidden_size=16,
    attention_heads=2,
    intermediate_size=32,
    num_hidden_layers=4,
    num_global_layers=2,
    intermediate_layers_indices=[1, 3],
    vision_output_dim=16 * 3,
    image_size=28,
    patch_size=14,
    max_num_tiles=4,
    norm_eps=1e-5,
    hidden_act="gelu",
)

TEXT = dict(
    vocab_size=64,
    hidden_size=24,
    num_attention_heads=4,
    num_key_value_heads=2,
    intermediate_size=48,
    num_hidden_layers=5,
    cross_attention_layers=[1, 3],
    rms_norm_eps=1e-5,
    max_position_embeddings=8192,
    rope_parameters={
        "rope_type": "llama3",
        "rope_theta": 10000.0,
        "factor": 8.0,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_max_position_embeddings": 1024,
    },
    tie_word_embeddings=False,
    bos_token_id=1,
    eos_token_id=2,
    pad_token_id=3,
)

INPUT_IDS = [
    [1, 7, 9, IMAGE_TOKEN, 11, 5, 21, 30],
    [IMAGE_TOKEN, 1, 7, 9, 13, 40, 22, 6],
]

# Each prompt's image: its tile arrangement (rows x columns), the processor's aspect ratio
# id (its index among the supported arrangements, plus one).
ARRANGEMENTS = [(1, 2), (2, 2)]
SUPPORTED = [(1, 1), (1, 2), (1, 3), (1, 4), (2, 1), (2, 2), (3, 1), (4, 1)]


def hub_name(name: str) -> str:
    """A `transformers` 5 state-dict name under the Hub checkpoint's (4.x) layout."""
    for new, old in (
        ("model.vision_model.", "vision_model."),
        ("model.multi_modal_projector.", "multi_modal_projector."),
        ("model.language_model.", "language_model.model."),
        ("lm_head.", "language_model.lm_head."),
    ):
        if name.startswith(new):
            return old + name[len(new):]
    raise ValueError(f"an unexpected parameter {name}")


def main() -> None:
    config = MllamaConfig(
        vision_config=VISION,
        text_config=TEXT,
        image_token_index=IMAGE_TOKEN,
    )
    config._attn_implementation = "eager"
    model = build(lambda: MllamaForConditionalGeneration(config), seed=4321)
    init_weights(model)
    assert model.model.language_model.embed_tokens.weight.shape[0] == TEXT["vocab_size"] + 8

    tiles = VISION["max_num_tiles"]
    pixel_values = torch.randn(2, 1, tiles, 3, 28, 28, dtype=torch.float64)
    aspect_ratio_ids = torch.tensor([[SUPPORTED.index(a) + 1] for a in ARRANGEMENTS])
    aspect_ratio_mask = torch.zeros(2, 1, tiles, dtype=torch.long)
    num_tiles = []
    for row, (h, w) in enumerate(ARRANGEMENTS):
        aspect_ratio_mask[row, 0, : h * w] = 1
        num_tiles.append([h * w])
    input_ids = torch.tensor(INPUT_IDS)
    cross_attention_mask = torch.from_numpy(
        convert_sparse_cross_attention_mask_to_dense(
            [get_cross_attention_token_mask(ids, IMAGE_TOKEN) for ids in INPUT_IDS],
            num_tiles=num_tiles,
            max_num_tiles=tiles,
            length=input_ids.shape[1],
        )
    )

    capture = Capture()
    capture.output("vision", model.model.vision_model)
    capture.output("projected", model.model.multi_modal_projector)
    capture.output("layer1", model.model.language_model.layers[1])
    capture.output("hidden", model.model.language_model.norm)
    with torch.no_grad():
        logits = model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            aspect_ratio_ids=aspect_ratio_ids,
            aspect_ratio_mask=aspect_ratio_mask,
            cross_attention_mask=cross_attention_mask,
            use_cache=False,
        ).logits
        values = dict(capture.values)
        text_logits = model(input_ids=input_ids, use_cache=False).logits

    vision = values["vision"].last_hidden_state
    assert vision.shape == (2, 1, tiles, 5, VISION["vision_output_dim"]), vision.shape
    cross_states = values["projected"].reshape(-1, 5, TEXT["hidden_size"])

    io = {
        "input_ids": input_ids.to(torch.float64),
        "pixel_values": pixel_values,
        "aspect_ratio_ids": aspect_ratio_ids.to(torch.float64),
        "aspect_ratio_mask": aspect_ratio_mask.to(torch.float64),
        "cross_attention_mask": cross_attention_mask.to(torch.float64),
        "vision": vision,
        "cross_states": cross_states,
        "layer1": values["layer1"],
        "hidden": values["hidden"],
        "logits": logits,
        "text_logits": text_logits,
    }
    tensors = weights(model, rename=hub_name)
    write(OUT / "toy.safetensors", tensors, io_tensors(io))
    write_config_json(OUT / "toy.config.json", config, ["MllamaForConditionalGeneration"])
    print(shapes(io_tensors(io)))
    print(len(tensors), "weights")


if __name__ == "__main__":
    main()
