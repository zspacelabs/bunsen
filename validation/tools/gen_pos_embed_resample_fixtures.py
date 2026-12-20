"""Generate the position-table resample fixture: torch's bicubic `interpolate`, by both rules.

`blocks::images::patching::pos_embed_resample::PosEmbedResample` is checked against the two
calls that resample a ViT's learnt position table to another patch grid, in
`testdata/vit/pos_embed_resample.safetensors`:

- to size: `transformers`' `Dinov2Embeddings.interpolate_pos_encoding`,
  `interpolate(size=(h, w), mode="bicubic", align_corners=False)`;
- scale + offset: upstream `DINOv2`'s `DinoVisionTransformer.interpolate_pos_encoding` (as
  Video-Depth-Anything pins it), `interpolate(scale_factor=((h + 0.1) / M, (w + 0.1) / M),
  mode="bicubic", antialias=False)`: torch takes the output size from the scale factor
  (`floor(M * s)`, asserted to be the grid as upstream does) and then samples with the given
  scale factor, not with the sizes' ratio.

The table is `DINOv2-S`'s shape (a 37x37 grid, 518x518 in 14x14 patches) at 4 channels,
seeded at random; each call runs on the CPU in float64 (the references widen to float32;
float64 shows the rule's own arithmetic), stored as float64:

- `table`, `[1, 37 * 37, 4]`: the patch rows of the table, row by row (no prefix row);
- `{rule}_{h}x{w}`, `[1, h * w, 4]`, for `rule` in `to_size` and `scale_offset`: the table
  resampled to an `h x w` grid, for 37x66 (518x924, a 16:9 input) and 19x27 (a smaller,
  downsampled one).

Run from the repository root:

    /media/Data/bunsen-tmp/timm/venv/bin/python -I validation/tools/gen_pos_embed_resample_fixtures.py

Pinned versions used to produce the committed fixture: torch 2.15.0, safetensors 0.8.0.
"""

import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from toy_fixture import TESTDATA, write  # noqa: E402

OUT = TESTDATA / "vit" / "pos_embed_resample.safetensors"
SIDE = 37
CHANNELS = 4
OFFSET = 0.1
GRIDS = [(37, 66), (19, 27)]


def to_size(table: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """`transformers`' call: the table's grid interpolated to `(h, w)`."""
    grid = table.reshape(1, SIDE, SIDE, CHANNELS).permute(0, 3, 1, 2)
    out = F.interpolate(grid, size=(h, w), mode="bicubic", align_corners=False)
    return out.permute(0, 2, 3, 1).reshape(1, -1, CHANNELS)


def scale_offset(table: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Upstream `DINOv2`'s call: a scale factor of the grid plus the offset over the table's
    side, per axis (its `w0` is the rows: it reads `B, nc, w, h = x.shape`)."""
    sqrt_n = math.sqrt(SIDE * SIDE)
    sx, sy = float(h + OFFSET) / sqrt_n, float(w + OFFSET) / sqrt_n
    grid = table.reshape(1, SIDE, SIDE, CHANNELS).permute(0, 3, 1, 2)
    out = F.interpolate(grid, scale_factor=(sx, sy), mode="bicubic", antialias=False)
    assert tuple(out.shape[-2:]) == (h, w), out.shape
    return out.permute(0, 2, 3, 1).reshape(1, -1, CHANNELS)


def main() -> None:
    torch.manual_seed(5180)
    table = torch.randn(1, SIDE * SIDE, CHANNELS, dtype=torch.float64)
    tensors = {"table": table}
    for h, w in GRIDS:
        tensors[f"to_size_{h}x{w}"] = to_size(table, h, w)
        tensors[f"scale_offset_{h}x{w}"] = scale_offset(table, h, w)
    tensors = {k: v.contiguous() for k, v in tensors.items()}
    print({k: tuple(v.shape) for k, v in tensors.items()})
    write(OUT, tensors)


if __name__ == "__main__":
    main()
