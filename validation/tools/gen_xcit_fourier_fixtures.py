"""Generate the Fourier position encoding's fixture: timm's own XCiT `PositionalEncodingFourier`.

`blocks::images::patching::fourier_position::FourierPositionEncoding` is checked against timm's
`PositionalEncodingFourier`, in `testdata/xcit/fourier_position.safetensors`: 32 features per
axis projected to a width of 16, over a 3x4 grid (not square, so a transposed grid shows):

- `pos.*`: the projection's weights under timm's names (`token_projection`), seeded at random;
- `y`, `[1, 12, 16]`: the encoding of each cell, row by row, as XCiT adds it to the patches.

Run from the repository root:

    /media/Data/bunsen-tmp/timm/venv/bin/python -I validation/tools/gen_xcit_fourier_fixtures.py

Pinned versions used to produce the committed fixture: timm 1.0.31, torch 2.15.0, safetensors 0.8.0.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch  # noqa: E402
from timm.models.xcit import PositionalEncodingFourier  # noqa: E402

from toy_fixture import TESTDATA, init_weights, write  # noqa: E402

OUT = TESTDATA / "xcit"
GRID = (3, 4)


def main() -> None:
    torch.manual_seed(4740)
    pos = PositionalEncodingFourier(hidden_dim=32, dim=16).to(torch.float64).eval()
    init_weights(pos)
    with torch.no_grad():
        # As `Xcit.forward_features` adds it: `[B, C, H, W]` to `[B, H * W, C]`.
        y = pos(1, *GRID).reshape(1, 16, -1).permute(0, 2, 1)
    tensors = {f"pos.{k}": v for k, v in pos.state_dict().items()}
    tensors["y"] = y
    print(sorted(tensors), tuple(y.shape))
    OUT.mkdir(exist_ok=True)
    write(
        OUT / "fourier_position.safetensors",
        {k: v.float().contiguous() for k, v in tensors.items()},
    )


if __name__ == "__main__":
    main()
