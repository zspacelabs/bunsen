"""Generate the beit kit's toy fixtures: tiny seeded timm `Beit`s and their answers.

Three toys, each timm's own `timm.models.beit.Beit` on 16x16 images in 4x4 patches (a 4x4
grid), 16 wide, two layers of two heads, 10 classes, pooled by the patch tokens' mean and its
norm (`fc_norm`), with layer scale (`init_values`):

- `toy_beit`: as timm's checkpoints are built: each layer's own relative position bias
  (`use_rel_pos_bias`), no position embedding;
- `toy_beit_abs_pos`: a learnt position embedding (`use_abs_pos_emb`) and no relative position
  bias;
- `toy_beit_headless`: `toy_beit` with no classifier (`num_classes=0`): the output is the pooled
  features.

The toy test builds each as bunsen's `BeitContractConfig`.

Each is built in float64 on the CPU with seeded weights: the norms' gains and shifts random, so
a misplaced norm shows. A two-image `[2, 3, 16, 16]` batch runs through
`forward_intermediates` (each layer's patch tokens as a map), the pooled features and the
logits. The fixture is the weights under timm's own state-dict names (what its hub safetensors
hold) and `io.*`: `images`, `layer_0`, `layer_1`, `features` (`forward_features`), `pooled`,
`logits`.

Run from the repository root:

    /media/Data/bunsen-tmp/timm/venv/bin/python -I validation/tools/gen_beit_toy_fixtures.py

Pinned versions used to produce the committed fixtures: timm 1.0.31, torch 2.15.0,
safetensors 0.8.0, numpy 2.5.5.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch  # noqa: E402
from timm.models.beit import Beit  # noqa: E402

from toy_fixture import (  # noqa: E402
    TESTDATA,
    build,
    init_weights,
    io_tensors,
    weights,
    write,
)

OUT = TESTDATA / "beit"

BEIT = dict(use_abs_pos_emb=False, use_rel_pos_bias=True)

# Each toy's seed is its position here: a new toy goes at the end.
TOYS = {
    "toy_beit": BEIT,
    "toy_beit_abs_pos": dict(use_abs_pos_emb=True, use_rel_pos_bias=False),
    "toy_beit_headless": dict(BEIT, num_classes=0),
}


def main() -> None:
    for i, (name, args) in enumerate(TOYS.items()):
        args = dict(dict(num_classes=10, init_values=0.1), **args)
        model = build(
            lambda: Beit(img_size=16, patch_size=4, embed_dim=16, depth=2, num_heads=2, **args),
            seed=6789 + i,
        )
        init_weights(model, norm_bias=0.1)
        torch.manual_seed(66 + i)
        images = torch.randn(2, 3, 16, 16, dtype=torch.float64)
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
