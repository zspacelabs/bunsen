"""Generate the class-attention blocks' fixtures: timm's own CaiT and XCiT blocks on seeded weights.

`blocks::transformers::models::vision_encoder::ClassAttentionBlock` is checked against timm's
class-attention blocks, in `testdata/cait/class_attention.safetensors`. Each case, 16 wide in 4
heads, `qkv_bias`, is:

- `{case}.block.*`: the block's weights under timm's names, seeded at random (its layer scales
  too);
- `{case}.x`, `[2, 10, 16]` (the class token, then 9 patch tokens), and `{case}.y`: the tokens
  after the block.

The cases: `cait`, CaiT's `LayerScaleBlockClassAttn` (it takes the patch tokens and the class
token apart and returns the class token, which `y` puts back before the patch tokens); `xcit`,
XCiT's `ClassAttentionBlock`; and `xcit_tokens_norm`, with `tokens_norm`.

Run from the repository root:

    /media/Data/bunsen-tmp/timm/venv/bin/python -I validation/tools/gen_class_attn_fixtures.py

Pinned versions used to produce the committed fixture: timm 1.0.31, torch 2.15.0, safetensors 0.8.0.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch  # noqa: E402
from timm.models.cait import LayerScaleBlockClassAttn  # noqa: E402
from timm.models.xcit import ClassAttentionBlock  # noqa: E402

from toy_fixture import TESTDATA, init_weights, write  # noqa: E402

OUT = TESTDATA / "cait"


def main() -> None:
    tensors = {}
    cases = {
        "cait": lambda: LayerScaleBlockClassAttn(dim=16, num_heads=4, qkv_bias=True),
        "xcit": lambda: ClassAttentionBlock(dim=16, num_heads=4, qkv_bias=True),
        "xcit_tokens_norm": lambda: ClassAttentionBlock(
            dim=16, num_heads=4, qkv_bias=True, tokens_norm=True
        ),
    }
    for i, (name, make) in enumerate(cases.items()):
        torch.manual_seed(4680 + i)
        block = make().to(torch.float64).eval()
        init_weights(block, norm_bias=0.1)
        x = torch.randn(2, 10, 16, dtype=torch.float64)
        with torch.no_grad():
            if name == "cait":
                y = torch.cat([block(x[:, 1:], x[:, :1]), x[:, 1:]], dim=1)
            else:
                y = block(x)
        for k, v in block.state_dict().items():
            tensors[f"{name}.block.{k}"] = v
        tensors[f"{name}.x"] = x
        tensors[f"{name}.y"] = y
        print(name, sorted(k for k in block.state_dict()))
    write(
        OUT / "class_attention.safetensors",
        {k: v.float().contiguous() for k, v in tensors.items()},
    )


if __name__ == "__main__":
    main()
