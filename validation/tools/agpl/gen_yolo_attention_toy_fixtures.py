# SPDX-License-Identifier: AGPL-3.0-only
"""Generate the spatial attention's toy fixtures: the reference package's attention and attention layer.

This script imports the `ultralytics` package (AGPL-3.0), so it is AGPL-3.0 itself, and sits in
`validation/tools/agpl/` beside that licence. It builds the package's own blocks with seeded random
weights; no trained weights are involved, and nothing in bunsen's crates imports or derives from
this file.

`blocks::images::attention::SpatialSelfAttention`, and the attention layer the YOLO11 and YOLO26
classifiers compose from it (two residual steps), are checked against:

- `toy_spatial_attention.safetensors`: the package's attention over a map, 128 channels in 2 heads
  (the package's rule, one head per 64 channels), its query and key width half the value width;
- `toy_attention_layer.safetensors`: the package's attention layer on the same width: the input
  plus the attention, then that plus a two-conv feed-forward.

Each holds the block's weights under the package's names, and `io.x`, a `[2, 128, 5, 6]` map (30
positions, so the score matrix is not square in any padded sense), and `io.y`, the block's output.
The batch norms' gains, shifts and running statistics are random, so a misplaced norm shows. The
weights are rounded to float32, as written, and the reference runs in float64 on them.

Run from the repository root:

    /media/Data/bunsen-tmp/ultralytics/venv/bin/python -I \\
        validation/tools/agpl/gen_yolo_attention_toy_fixtures.py

Pinned versions used to produce the committed fixtures: ultralytics 8.4.228, torch 2.15.0.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from ultralytics.nn.modules.block import Attention, PSABlock  # noqa: E402

from toy_fixture import (  # noqa: E402
    TESTDATA,
    build,
    init_running_stats,
    init_weights,
    io_tensors,
    write,
)

OUT = TESTDATA / "yolo"

CHANNELS = 128
HEADS = 2

# Each toy's seed is its position here: a new toy goes at the end.
TOYS = {
    "toy_spatial_attention": lambda: Attention(CHANNELS, num_heads=HEADS, attn_ratio=0.5),
    "toy_attention_layer": lambda: PSABlock(CHANNELS, attn_ratio=0.5, num_heads=HEADS),
}


def norm_names(model: torch.nn.Module) -> set:
    """The parameter names of the model's batch norms."""
    names = set()
    for prefix, module in model.named_modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            names.update(f"{prefix}.{name}" for name, _ in module.named_parameters())
    return names


def main() -> None:
    for i, (name, make) in enumerate(TOYS.items()):
        block = build(make, seed=2468 + i)
        norms = norm_names(block)
        init_weights(block, norm_bias=0.1, is_norm=lambda n: n in norms and n.endswith(".weight"))
        init_running_stats(block)
        # The fixture stores float32: the reference runs on the weights rounded to it.
        block = block.float().double().eval()

        torch.manual_seed(97 + i)
        x = torch.randn(2, CHANNELS, 5, 6, dtype=torch.float64)
        with torch.no_grad():
            y = block(x)

        weights = {
            k: v.float().contiguous()
            for k, v in block.state_dict().items()
            if not k.endswith(".num_batches_tracked")
        }
        write(OUT / f"{name}.safetensors", weights, io_tensors({"x": x, "y": y}))
        print(name, tuple(y.shape), len(weights), "weights")


if __name__ == "__main__":
    main()
