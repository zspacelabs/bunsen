"""Generate the conv-stem patch embedding's fixture: timm's own XCiT `ConvPatchEmbed` on seeded weights.

`blocks::images::patching::conv_patch_embed::ConvPatchEmbed` is checked against timm's
`ConvPatchEmbed`, in `testdata/xcit/conv_patch_embed.safetensors`. Each case embeds 32x32 images
of 3 channels at a width of 32:

- `{case}.embed.*`: its weights and batch-norm statistics under timm's names, seeded at random;
- `{case}.x`, `[2, 3, 32, 32]`, and `{case}.y`: the patch tokens, `[2, patches, 32]`.

The cases: `p16`, four `3x3` stride-2 convs (a 2x2 grid), and `p8`, three (a 4x4 grid).

Run from the repository root:

    /media/Data/bunsen-tmp/timm/venv/bin/python -I validation/tools/gen_xcit_embed_fixtures.py

Pinned versions used to produce the committed fixture: timm 1.0.31, torch 2.15.0, safetensors 0.8.0.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch  # noqa: E402
from timm.models.xcit import ConvPatchEmbed  # noqa: E402

from toy_fixture import TESTDATA, init_running_stats, init_weights, write  # noqa: E402

OUT = TESTDATA / "xcit"


def main() -> None:
    tensors = {}
    for i, patch in enumerate([16, 8]):
        case = f"p{patch}"
        torch.manual_seed(4730 + i)
        embed = ConvPatchEmbed(img_size=32, patch_size=patch, embed_dim=32).to(torch.float64).eval()
        init_weights(embed, norm_bias=0.1)
        init_running_stats(embed)
        x = torch.randn(2, 3, 32, 32, dtype=torch.float64)
        with torch.no_grad():
            y, _ = embed(x)
        for k, v in embed.state_dict().items():
            if "num_batches" not in k:
                tensors[f"{case}.embed.{k}"] = v
        tensors[f"{case}.x"] = x
        tensors[f"{case}.y"] = y
        print(case, tuple(y.shape), sorted(k for k in embed.state_dict() if "num_batches" not in k))
    OUT.mkdir(exist_ok=True)
    write(
        OUT / "conv_patch_embed.safetensors",
        {k: v.float().contiguous() for k, v in tensors.items()},
    )


if __name__ == "__main__":
    main()
