"""Generate the talking-heads attention's fixtures: timm's own CaiT attention on seeded weights.

`blocks::transformers::attention::talking_heads` and `CausalSelfAttention`'s talking heads are
checked against timm's `cait.py` `TalkingHeadAttn`, in `testdata/cait/talking_heads.safetensors`:

- `attn.*`: a `TalkingHeadAttn` (16 wide, 4 heads, `qkv_bias`) under timm's names, seeded at
  random: `qkv`, `proj_l` and `proj_w` (the `4x4` head mixes, before and after the softmax),
  `proj`;
- `x`, `[2, 9, 16]`, and `y`: the attention of it.

Run from the repository root:

    /media/Data/bunsen-tmp/timm/venv/bin/python -I validation/tools/gen_cait_attn_fixtures.py

Pinned versions used to produce the committed fixture: timm 1.0.31, torch 2.15.0, safetensors 0.8.0.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch  # noqa: E402
from timm.models.cait import TalkingHeadAttn  # noqa: E402

from toy_fixture import TESTDATA, init_weights, write  # noqa: E402

OUT = TESTDATA / "cait"


def main() -> None:
    torch.manual_seed(3579)
    attn = TalkingHeadAttn(dim=16, num_heads=4, qkv_bias=True).to(torch.float64).eval()
    init_weights(attn)
    x = torch.randn(2, 9, 16, dtype=torch.float64)
    with torch.no_grad():
        y = attn(x)
    tensors = {f"attn.{k}": v for k, v in attn.state_dict().items()}
    tensors.update(x=x, y=y)
    write(
        OUT / "talking_heads.safetensors",
        {k: v.float().contiguous() for k, v in tensors.items()},
    )
    print({k: tuple(v.shape) for k, v in tensors.items()})


if __name__ == "__main__":
    main()
