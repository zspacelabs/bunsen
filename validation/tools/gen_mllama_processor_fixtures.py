#!/usr/bin/env python3
"""Generate the Mllama (Llama 3.2 Vision) processor fixtures.

Run once; commit the outputs. Regenerating is not part of CI.

    python3 -m venv /tmp/pkvenv
    /tmp/pkvenv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
    /tmp/pkvenv/bin/pip install transformers safetensors pillow
    /tmp/pkvenv/bin/python -I validation/tools/gen_mllama_processor_fixtures.py

Pinned versions used to produce the committed fixtures:
    transformers 5.19.0, pillow 13.0.0, safetensors 0.8.0

`transformers`' own `MllamaImageProcessorPil` (the processor it builds without torchvision),
and the processor's cross-attention mask:

`processor.safetensors`
    The processor at 56-pixel tiles (Llama 3.2 Vision's are 560; the arithmetic is the same
    at any size, and the tiles are a hundredth the bytes), up to 4 tiles, CLIP's mean and
    std, bilinear, over two prompts: prompt 0's images `banana.jpg` (512 x 384, from
    `bunsen-test-images`; 2 x 2 tiles, downscaled) and `wide` (140 x 60: 3 tiles, downscaled);
    prompt 1's `tall` (30 x 90: 2 tiles, not resized) and `square` (130 x 125: 4 tiles,
    downscaled). The synthetic images are `pattern(width, height)`'s, which the tests
    compute too. Tensors: `pixel_values` `[2, 2, 4, 3, 56, 56]`, `aspect_ratio_ids`
    `[2, 2]`, `aspect_ratio_mask` `[2, 2, 4]`.
`processor.json`
    - `canvas`: for image sizes on a grid, at Llama 3.2 Vision's 560-pixel tiles, up to 4
      tiles: the canvas `get_optimal_tiled_canvas` picks and the size
      `get_image_size_fit_to_canvas` resizes to.
    - `cross`: prompts' token ids with image tokens, each image's tile count, and the
      processor's dense cross-attention mask over them.
"""

import json
import pathlib
import sys

import numpy as np
from PIL import Image
from transformers.models.mllama.image_processing_pil_mllama import (
    MllamaImageProcessorPil,
    get_image_size_fit_to_canvas,
    get_optimal_tiled_canvas,
)
from transformers.models.mllama.processing_mllama import (
    convert_sparse_cross_attention_mask_to_dense,
    get_cross_attention_token_mask,
)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from toy_fixture import ROOT, TESTDATA, write, write_json  # noqa: E402

import torch  # noqa: E402

OUT = TESTDATA / "mllama"

IMAGES = ROOT / "crates/dev/bunsen-test-images/testdata"

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


def pattern(width: int, height: int) -> Image.Image:
    """A synthetic RGB image: `(7x + 3y, x * y / 5, 255 - 2x - y)` per pixel, each mod 256,
    `x` the column and `y` the row; smooth and sharp edges both."""
    x = np.arange(width)[None, :]
    y = np.arange(height)[:, None]
    r = (7 * x + 3 * y) % 256
    g = (x * y // 5) % 256
    b = (255 - 2 * x - y) % 256
    return Image.fromarray(np.stack([r, g, b], axis=-1).astype(np.uint8), "RGB")


def processor_fixture() -> None:
    processor = MllamaImageProcessorPil(
        size={"height": 56, "width": 56},
        max_image_tiles=4,
        image_mean=CLIP_MEAN,
        image_std=CLIP_STD,
        resample=2,
    )
    images = [
        [Image.open(IMAGES / "banana.jpg").convert("RGB"), pattern(140, 60)],
        [pattern(30, 90), pattern(130, 125)],
    ]
    out = processor(images=images, return_tensors="np")
    assert out["num_tiles"] == [[4, 3], [2, 4]], out["num_tiles"]
    io = {
        "pixel_values": torch.from_numpy(out["pixel_values"]),
        "aspect_ratio_ids": torch.from_numpy(out["aspect_ratio_ids"]).to(torch.float32),
        "aspect_ratio_mask": torch.from_numpy(out["aspect_ratio_mask"]).to(torch.float32),
    }
    write(OUT / "processor.safetensors", io)
    print({k: tuple(v.shape) for k, v in io.items()}, out["aspect_ratio_ids"].tolist())


def canvas_cases() -> list:
    sizes = [1, 14, 200, 333, 559, 560, 561, 800, 1119, 1120, 1121, 1500, 1680, 2240, 3000]
    cases = []
    for h in sizes:
        for w in sizes:
            canvas = get_optimal_tiled_canvas(h, w, 4, 560)
            canvas = [int(c) for c in canvas]
            fit = get_image_size_fit_to_canvas(h, w, canvas[0], canvas[1], 560)
            cases.append({"size": [h, w], "canvas": canvas, "fit": [int(f) for f in fit]})
    return cases


IMAGE = 128256


def cross_cases() -> list:
    prompts = [
        ([IMAGE, 128000, 5, 6, 7], [3]),
        ([128000, 5, IMAGE, 6, 7, 8], [4]),
        ([128000, IMAGE, 5, 6, IMAGE, 7, 8], [2, 1]),
        ([IMAGE, IMAGE, 128000, 5, 6], [1, 4]),
        ([128000, 5, 6], []),
    ]
    cases = []
    for ids, tiles in prompts:
        sparse = get_cross_attention_token_mask(ids, IMAGE)
        dense = convert_sparse_cross_attention_mask_to_dense(
            [sparse], num_tiles=[tiles], max_num_tiles=4, length=len(ids)
        ) if tiles else np.zeros((1, len(ids), 0, 4), dtype=np.int64)
        cases.append({"ids": ids, "num_tiles": tiles, "mask": dense[0].tolist()})
    return cases


def main() -> None:
    processor_fixture()
    write_json(
        OUT / "processor.json",
        {"canvas": canvas_cases(), "cross": cross_cases()},
        indent=None,
    )


if __name__ == "__main__":
    main()
