# SPDX-License-Identifier: AGPL-3.0-only
"""Generate the YOLO detection line's toy fixtures: the reference package's blocks, seeded.

This script imports the `ultralytics` package (AGPL-3.0), so it is AGPL-3.0 itself, and sits in
`validation/tools/agpl/` beside that licence. It builds the package's own blocks with seeded random
weights; no trained weights are involved, and nothing in bunsen's crates imports or derives from
this file.

- `toy_v8_pooling_aggregation.safetensors`: the package's pooling aggregation in YOLOv8's form, on
  32 channels to 24: a 1x1 entry conv block to half the width, three chained 5x5 stride-1 max
  pools, the concat of the entry and every pool, a 1x1 conv block. The pinned package builds the
  entry unactivated; the YOLOv8 detection checkpoints carry it activated (SiLU), so the toy
  restores that (`scratch/yolo26/SPEC.md` `[ys_det_blocks]`). Every batch norm's epsilon is the
  checkpoints' 1e-3.

Each holds the block's weights under the package's names, `io.x` (a `[2, 32, 9, 11]` map: odd
sides, so the pools' padding shows at every edge) and `io.y`, the block's output. The batch
norms' gains, shifts and running statistics are random, so a misplaced norm shows. The weights
are rounded to float32, as written, and the reference runs in float64 on them.

Run from the repository root:

    /media/Data/bunsen-tmp/ultralytics/venv/bin/python -I \\
        validation/tools/agpl/gen_yolo_det_toy_fixtures.py

Pinned versions used to produce the committed fixtures: ultralytics 8.4.228, torch 2.15.0.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from ultralytics.nn.modules.block import SPPF  # noqa: E402

from toy_fixture import (  # noqa: E402
    TESTDATA,
    build,
    init_running_stats,
    init_weights,
    io_tensors,
    write,
)

OUT = TESTDATA / "yolo"

NORM_EPS = 1e-3
"""Every batch norm's epsilon in the YOLOv8 detection checkpoints."""


def v8_pooling_aggregation() -> torch.nn.Module:
    """The pooling aggregation as the YOLOv8 detection checkpoints hold it: entry activated."""
    block = SPPF(32, 24, k=5)
    block.cv1.act = torch.nn.SiLU()
    return block


# Each toy's seed is its position here: a new toy goes at the end.
TOYS = {
    "toy_v8_pooling_aggregation": (v8_pooling_aggregation, (2, 32, 9, 11)),
}


def norm_names(model: torch.nn.Module) -> set:
    """The parameter names of the model's batch norms."""
    names = set()
    for prefix, module in model.named_modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            names.update(f"{prefix}.{name}" for name, _ in module.named_parameters())
    return names


def set_norm_eps(model: torch.nn.Module, eps: float) -> None:
    """Sets every batch norm's epsilon."""
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eps = eps


def main() -> None:
    for i, (name, (make, shape)) in enumerate(TOYS.items()):
        block = build(make, seed=3579 + i)
        set_norm_eps(block, NORM_EPS)
        norms = norm_names(block)
        init_weights(block, norm_bias=0.1, is_norm=lambda n: n in norms and n.endswith(".weight"))
        init_running_stats(block)
        # The fixture stores float32: the reference runs on the weights rounded to it.
        block = block.float().double().eval()

        torch.manual_seed(131 + i)
        x = torch.randn(*shape, dtype=torch.float64)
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
