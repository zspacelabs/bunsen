"""Generate the xcit kit's toy fixtures: tiny seeded timm `Xcit`s and their answers.

Four toys, each timm's own `timm.models.xcit.Xcit` on 32x32 images, 32 wide, two layers of four
heads, two class-attention blocks (`cls_attn_layers`), 10 classes:

- `toy_xcit`: as timm's nano checkpoints are built: patches of 16 (a 2x2 grid), the class
  blocks' second norm the class token's alone, the class token's pool;
- `toy_xcit_p8`: patches of 8 (a 4x4 grid), the class blocks' second norm every token's
  (`tokens_norm`), as the larger checkpoints are built;
- `toy_xcit_avg`: `toy_xcit` pooled by the patch tokens' mean (`global_pool='avg'`);
- `toy_xcit_headless`: `toy_xcit` with no classifier (`num_classes=0`): the output is the pooled
  features.

The toy test builds each as bunsen's `XcitContractConfig`.

Each is built in float64 on the CPU with seeded weights: the norms' gains and shifts and the
layer scales random, and the batch norms' running statistics too, so a misplaced one shows. A
two-image `[2, 3, 32, 32]` batch runs through `forward_intermediates` (each layer's patch tokens
as a map), the pooled features and the logits. The fixture is the weights under timm's own
state-dict names (what its hub safetensors hold, `num_batches_tracked` too) and `io.*`:
`images`, `layer_0`, `layer_1`, `features` (`forward_features`), `pooled`, `logits`.

Run from the repository root:

    /media/Data/bunsen-tmp/timm/venv/bin/python -I validation/tools/gen_xcit_toy_fixtures.py

Pinned versions used to produce the committed fixtures: timm 1.0.31, torch 2.15.0,
safetensors 0.8.0, numpy 2.5.5.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch  # noqa: E402
from timm.models.xcit import Xcit  # noqa: E402

from toy_fixture import (  # noqa: E402
    TESTDATA,
    build,
    init_running_stats,
    init_weights,
    io_tensors,
    weights,
    write,
)

OUT = TESTDATA / "xcit"

# Each toy's seed is its position here: a new toy goes at the end.
TOYS = {
    "toy_xcit": dict(),
    "toy_xcit_p8": dict(patch_size=8, tokens_norm=True),
    "toy_xcit_avg": dict(global_pool="avg"),
    "toy_xcit_headless": dict(num_classes=0),
}


def main() -> None:
    for i, (name, args) in enumerate(TOYS.items()):
        args = dict(dict(num_classes=10, patch_size=16), **args)
        model = build(
            lambda: Xcit(img_size=32, embed_dim=32, depth=2, num_heads=4, **args),
            seed=7950 + i,
        )
        init_weights(model, norm_bias=0.1)
        init_running_stats(model)
        torch.manual_seed(97 + i)
        images = torch.randn(2, 3, 32, 32, dtype=torch.float64)
        with torch.no_grad():
            layers = model.forward_intermediates(images, intermediates_only=True)
            features = model.forward_features(images)
            pooled = model.forward_head(features, pre_logits=True)
            logits = model(images)
        assert len(layers) == 2, len(layers)
        io = {"images": images, "features": features, "pooled": pooled, "logits": logits}
        io.update({f"layer_{k}": x for k, x in enumerate(layers)})
        write(OUT / f"{name}.safetensors", weights(model), io_tensors(io))
        print(name, {k: tuple(v.shape) for k, v in io.items()}, len(weights(model)))


if __name__ == "__main__":
    main()
