#!/usr/bin/env python3
"""Generate the DPT eval-transform fixture: both references' aspect-kept sizes, and OpenCV's cubic.

Run once; commit the output. Regenerating is not part of CI.

    git clone https://github.com/DepthAnything/Video-Depth-Anything /path/to/vda
    git -C /path/to/vda checkout 4f5ae23172ba60fd7bc11ef671cca678842c7072
    python3 -m venv venv
    venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu
    venv/bin/pip install transformers==5.22.1 opencv-python-headless==5.1.0.95 numpy safetensors
    venv/bin/python -I validation/tools/gen_dpt_transform_fixtures.py /path/to/vda

Pinned versions used to produce the committed fixture: torch 2.15.0+cpu, transformers 5.22.1,
opencv-python-headless 5.1.0.95 (cv2 5.1.0), numpy 2.5.4, safetensors 0.8.0, Python 3.14;
DepthAnything/Video-Depth-Anything at 4f5ae23 (its `util/transform.py` is Depth Anything V2's,
byte for byte, at a561b84).

`kits::images::support::transform::ImageCropMode::FitMultiple` and
`ImageInterpolation::BicubicUnaliased` are checked against:

- `FitMultiple`'s `Nearest` rule: `transformers`' `get_resize_output_image_size` with
  `keep_aspect_ratio=True` (`DPTImageProcessor`, Depth Anything's `-hf` preprocessing): the
  scale nearer 1 of the two sides', each side rounded to the nearest multiple;
- its `LowerBound` rule: upstream's `Resize(keep_aspect_ratio=True, ensure_multiple_of=14,
  resize_method="lower_bound")`: the larger scale, each side rounded to the nearest multiple
  and raised to the next one when that falls below the target side;
- `BicubicUnaliased`: `cv2.resize(..., interpolation=cv2.INTER_CUBIC)` of float32 `[0, 1]`
  pixels, as Video-Depth-Anything's `infer_video_depth` calls it (`frame.astype(np.float32) /
  255.0`), unclamped;
- the two together: upstream's whole eval transform (`Resize`, `NormalizeImage`,
  `PrepareForNet`) on the seeded image.

Output, `crates/public/bunsen/testdata/images/dpt_transform.safetensors`, float64 unless
stated:

- `fit_sources` `[n, 2]`: source `[height, width]`s, each fitted to 518x518 at a multiple of 14;
- `fit_nearest`, `fit_lower_bound` `[n, 2]`: each rule's `[height, width]`;
- `image` `[23, 37, 3]`: seeded 8-bit RGB pixels (as their values);
- `bicubic_{h}x{w}` `[h, w, 3]`, float32: the image's `[0, 1]` pixels resized by OpenCV's cubic,
  for 29x52 (up), 11x16 (down) and 40x20 (up one axis, down the other);
- `eval_28` `[3, 28, 42]`, float32: upstream's eval transform of the image at 28 (a multiple of
  14), the `ImageNet` mean and std.
"""

import importlib.util
import pathlib
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from transformers.models.dpt.image_processing_dpt import (  # noqa: E402
    get_resize_output_image_size,
)

from toy_fixture import TESTDATA, shapes, write  # noqa: E402

OUT = TESTDATA / "images" / "dpt_transform.safetensors"
TARGET = 518
MULTIPLE = 14
SOURCES = [
    (1080, 1920),
    (1920, 1080),
    (720, 1280),
    (480, 640),
    (375, 500),
    (300, 400),
    (518, 518),
    (256, 256),
    (1000, 1000),
    (2000, 300),
    (100, 700),
    (17, 23),
]
IMAGE = (23, 37)
BICUBIC = [(29, 52), (11, 16), (40, 20)]
EVAL_TARGET = 28
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def upstream_transform(vda: pathlib.Path):
    """Upstream's `util/transform.py`, loaded from the checkout."""
    path = vda / "video_depth_anything" / "util" / "transform.py"
    spec = importlib.util.spec_from_file_location("vda_transform", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def lower_bound_resize(t, target: int):
    """Upstream's eval resize, as `infer_video_depth` builds it."""
    return t.Resize(
        width=target,
        height=target,
        resize_target=False,
        keep_aspect_ratio=True,
        ensure_multiple_of=MULTIPLE,
        resize_method="lower_bound",
        image_interpolation_method=cv2.INTER_CUBIC,
    )


def main() -> None:
    vda = pathlib.Path(sys.argv[1])
    t = upstream_transform(vda)
    tensors = {}

    nearest, lower = [], []
    for h, w in SOURCES:
        size = get_resize_output_image_size(
            torch.empty(3, h, w), (TARGET, TARGET), keep_aspect_ratio=True, multiple=MULTIPLE
        )
        nearest.append((size.height, size.width))
        lw, lh = lower_bound_resize(t, TARGET).get_size(w, h)
        lower.append((int(lh), int(lw)))
        print(f"{h}x{w}: nearest {nearest[-1]}, lower bound {lower[-1]}")
    tensors["fit_sources"] = torch.tensor(SOURCES, dtype=torch.float64)
    tensors["fit_nearest"] = torch.tensor(nearest, dtype=torch.float64)
    tensors["fit_lower_bound"] = torch.tensor(lower, dtype=torch.float64)

    rng = np.random.default_rng(5180)
    image = rng.integers(0, 256, size=(*IMAGE, 3), dtype=np.uint8)
    tensors["image"] = torch.from_numpy(image.astype(np.float64))
    pixels = image.astype(np.float32) / 255.0
    for h, w in BICUBIC:
        out = cv2.resize(pixels, (w, h), interpolation=cv2.INTER_CUBIC)
        assert out.dtype == np.float32 and out.shape == (h, w, 3), out.shape
        tensors[f"bicubic_{h}x{w}"] = torch.from_numpy(out)

    sample = {"image": pixels}
    for step in [
        lower_bound_resize(t, EVAL_TARGET),
        t.NormalizeImage(mean=MEAN, std=STD),
        t.PrepareForNet(),
    ]:
        sample = step(sample)
    tensors[f"eval_{EVAL_TARGET}"] = torch.from_numpy(sample["image"])

    tensors = {k: v.contiguous() for k, v in tensors.items()}
    print(shapes(tensors))
    write(OUT, tensors)


if __name__ == "__main__":
    main()
