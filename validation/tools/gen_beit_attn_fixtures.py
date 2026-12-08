"""Generate the grid position bias's fixtures: timm's own BEiT attention on seeded weights.

`blocks::transformers::attention::position_bias` and `CausalSelfAttention`'s position bias are
checked against timm's `beit.py`, in `testdata/beit/attention.safetensors`:

- `index.w{wh}x{ww}`: `gen_relative_position_index`, a window's pairs and its class token's
  three entries (cls to token, token to cls, cls to cls);
- `{case}.attn.*`: a BEiT block's `Attention` (16 wide, 2 heads, `qkv_bias`: `q_bias` and
  `v_bias`, no key bias) under timm's names, seeded at random, its `relative_position_bias_table`
  too;
- `{case}.x`, `[2, 1 + wh * ww, 16]`, and `{case}.y`: the attention of it.

The cases: `w3x4` (a non-square grid) and `w2x2`.

Run from the repository root:

    /media/Data/bunsen-tmp/timm/venv/bin/python -I validation/tools/gen_beit_attn_fixtures.py

Pinned versions used to produce the committed fixture: timm 1.0.31, torch 2.15.0, safetensors 0.8.0.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch  # noqa: E402
from timm.models.beit import Attention, gen_relative_position_index  # noqa: E402

from toy_fixture import TESTDATA, init_weights, write  # noqa: E402

OUT = TESTDATA / "beit"

WINDOWS = {"w3x4": (3, 4), "w2x2": (2, 2)}


def main() -> None:
    tensors = {}
    for i, (name, window) in enumerate(WINDOWS.items()):
        tensors[f"index.{name}"] = gen_relative_position_index(window).float()
        torch.manual_seed(2468 + i)
        attn = Attention(dim=16, num_heads=2, qkv_bias=True, window_size=window)
        attn = attn.to(torch.float64).eval()
        init_weights(attn)
        x = torch.randn(2, 1 + window[0] * window[1], 16, dtype=torch.float64)
        with torch.no_grad():
            y = attn(x)
        for k, v in attn.state_dict().items():
            if k in ("relative_position_index", "k_bias"):
                continue
            tensors[f"{name}.attn.{k}"] = v
        tensors[f"{name}.x"] = x
        tensors[f"{name}.y"] = y
        print(name, tuple(x.shape), tuple(attn.relative_position_bias_table.shape))
    write(
        OUT / "attention.safetensors",
        {k: v.float().contiguous() for k, v in tensors.items()},
    )


if __name__ == "__main__":
    main()
