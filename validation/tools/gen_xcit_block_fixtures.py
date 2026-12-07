"""Generate the cross-covariance blocks' fixture: two of timm's own XCiT `XCABlock`s on seeded weights.

`blocks::transformers::encoders::cross_covariance::CrossCovarianceStack` is checked against timm's
`XCABlock`s, in `testdata/xcit/blocks.safetensors`. Each block is 16 wide in 4 heads, `qkv_bias`,
over a 3x4 grid (not square, so a transposed grid shows):

- `blocks.{i}.*`: block `i`'s weights and batch-norm statistics under timm's names, seeded at
  random (its layer scales and temperatures too);
- `x`, `[2, 12, 16]`; `y{i}`, the tokens after block `i`.

Run from the repository root:

    /media/Data/bunsen-tmp/timm/venv/bin/python -I validation/tools/gen_xcit_block_fixtures.py

Pinned versions used to produce the committed fixture: timm 1.0.31, torch 2.15.0, safetensors 0.8.0.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch  # noqa: E402
from timm.models.xcit import XCABlock  # noqa: E402

from toy_fixture import TESTDATA, init_running_stats, init_weights, write  # noqa: E402

OUT = TESTDATA / "xcit"
GRID = (3, 4)


def main() -> None:
    torch.manual_seed(4720)
    blocks = torch.nn.ModuleList(
        [XCABlock(dim=16, num_heads=4, qkv_bias=True) for _ in range(2)]
    ).to(torch.float64).eval()
    init_weights(blocks, norm_bias=0.1)
    init_running_stats(blocks)
    with torch.no_grad():
        for block in blocks:
            block.attn.temperature.copy_(0.5 + torch.rand_like(block.attn.temperature))
    tensors = {f"blocks.{k}": v for k, v in blocks.state_dict().items()}
    x = torch.randn(2, GRID[0] * GRID[1], 16, dtype=torch.float64)
    tensors["x"] = x
    with torch.no_grad():
        for i, block in enumerate(blocks):
            x = block(x, *GRID)
            tensors[f"y{i}"] = x
    print(sorted(k for k in tensors if k.startswith("blocks.0.")))
    OUT.mkdir(exist_ok=True)
    write(
        OUT / "blocks.safetensors",
        {k: v.float().contiguous() for k, v in tensors.items() if "num_batches" not in k},
    )


if __name__ == "__main__":
    main()
