"""Generate the cross-covariance attention's fixture: timm's own XCiT `XCA` on seeded weights.

`blocks::transformers::attention::cross_covariance::CrossCovarianceAttention` is checked against
timm's `XCA`, in `testdata/xcit/xca.safetensors`. The attention is 16 wide in 4 heads, `qkv_bias`:

- `attn.*`: its weights under timm's names, seeded at random, its per-head `temperature` drawn
  from `[0.5, 1.5)`;
- `x`, `[2, 9, 16]`, and `y`: the attention's output over it.

Run from the repository root:

    /media/Data/bunsen-tmp/timm/venv/bin/python -I validation/tools/gen_xcit_xca_fixtures.py

Pinned versions used to produce the committed fixture: timm 1.0.31, torch 2.15.0, safetensors 0.8.0.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch  # noqa: E402
from timm.models.xcit import XCA  # noqa: E402

from toy_fixture import TESTDATA, init_weights, write  # noqa: E402

OUT = TESTDATA / "xcit"


def main() -> None:
    torch.manual_seed(4710)
    attn = XCA(16, num_heads=4, qkv_bias=True).to(torch.float64).eval()
    init_weights(attn)
    with torch.no_grad():
        attn.temperature.copy_(0.5 + torch.rand_like(attn.temperature))
    x = torch.randn(2, 9, 16, dtype=torch.float64)
    with torch.no_grad():
        y = attn(x)
    tensors = {f"attn.{k}": v for k, v in attn.state_dict().items()}
    tensors["x"] = x
    tensors["y"] = y
    print(sorted(tensors))
    OUT.mkdir(exist_ok=True)
    write(OUT / "xca.safetensors", {k: v.float().contiguous() for k, v in tensors.items()})


if __name__ == "__main__":
    main()
