"""Generate Video-Depth-Anything's toy fixtures: seeded upstream `TemporalModule`s and their
answers.

`blocks::images::attention::FrameSelfAttention` is checked against upstream
Video-Depth-Anything's `TemporalModule` (`video_depth_anything/motion_module/motion_module.py`,
AnimateDiff's motion module), the frame attention its DPT head runs at four sites. Each toy is
the upstream module itself, built with seeded weights: every norm's gain and shift random (so a
misplaced norm shows), and `proj_out` drawn like the rest (upstream zero-initializes it, which
would make the module the identity). The weights are rounded to float32 before the run, so the
answers are float64 computations on exactly the stored weights.

The input is a batch of clips x frames, `[clips * frames, channels, height, width]`, clip-major
as the DPT head holds it; it reaches the module as upstream's head hands it over
(`x.unflatten(0, (clips, frames)).permute(0, 2, 1, 3, 4)`), and the output comes back the same
way. Two clips or more, so a clip that leaked into another would show.

Toys, under `crates/public/bunsen/testdata/depth_anything/`:

`vda_temporal_toy.safetensors`
    The module as Video-Depth-Anything's head builds it (8 heads, one transformer block of two
    attention blocks, 32 groups, `temporal_max_len` the window), at 64 channels over a
    5-frame window; 2 clips of 3x4 maps.
`vda_temporal_deep_toy.safetensors`
    The module with its other knobs moved: 48 channels in 4 heads, two transformer blocks of
    one attention block each, 16 groups, a 3-frame window; 3 clips of 2x5 maps.

Each holds:

- the module's state dict in float32, under upstream's names (`temporal_transformer.*`),
  each attention's `pos_encoder.pe` buffer included: `[1, frames, channels]`, the position
  table as upstream computes it, in float32 (as a checkpoint stores it);
- `io.x`, the input; `io.y`, the module's output as upstream runs it, its position tables the
  float32 buffers; `io.exact_y`, the same run with each table computed in float64, the float64
  check's reference; `io.exact_pe`, `[frames, channels]`, that float64 table; all in float64.

Run from the repository root, with a checkout of the upstream repository (or its
`video_depth_anything/motion_module/` files and `LICENSE`) at 4f5ae23:

    /media/Data/bunsen-tmp/stackD/sd-depth-card/venv/bin/python -I \
        validation/tools/gen_video_depth_anything_toy_fixtures.py --upstream UPSTREAM

Upstream imports xFormers when it can; the venv has none, so the module takes its plain
attention path (`_attention`: `baddbmm`, softmax, `bmm`).

Pinned versions used to produce the committed fixtures: Video-Depth-Anything 4f5ae23,
torch 2.15.0+cpu, einops 0.8.2, safetensors 0.8.0.
"""

import argparse
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch  # noqa: E402

from toy_fixture import TESTDATA, build, init_weights, shapes, weights, write  # noqa: E402

OUT = TESTDATA / "depth_anything"

# Each toy: the module's knobs, and the input's clips, frames and map size.
TOYS = {
    "vda_temporal_toy": dict(
        module=dict(
            in_channels=64,
            num_attention_heads=8,
            num_transformer_block=1,
            num_attention_blocks=2,
            norm_num_groups=32,
            temporal_max_len=5,
        ),
        clips=2,
        frames=5,
        size=(3, 4),
        seed=1101,
    ),
    "vda_temporal_deep_toy": dict(
        module=dict(
            in_channels=48,
            num_attention_heads=4,
            num_transformer_block=2,
            num_attention_blocks=1,
            norm_num_groups=16,
            temporal_max_len=3,
        ),
        clips=3,
        frames=3,
        size=(2, 5),
        seed=1102,
    ),
}


def exact_table(frames: int, channels: int) -> torch.Tensor:
    """Upstream's `PositionalEncoding` table, `[frames, channels]`, computed in float64:
    `sin(p · f_i)` at column `2i`, `cos(p · f_i)` at `2i + 1`, `f_i = exp(2i · -ln(10000) /
    channels)`."""
    position = torch.arange(frames, dtype=torch.float64).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, channels, 2, dtype=torch.float64) * (-math.log(10000.0) / channels)
    )
    pe = torch.zeros(frames, channels, dtype=torch.float64)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


def run(module, x: torch.Tensor, clips: int, frames: int) -> torch.Tensor:
    """The module on a clip-major `[clips * frames, c, h, w]` batch, handed over and back as
    upstream's DPT head does."""
    video = x.unflatten(0, (clips, frames)).permute(0, 2, 1, 3, 4)
    y, _ = module(video, None, None, None)
    return y.permute(0, 2, 1, 3, 4).flatten(0, 1)


@torch.no_grad()
def make_toy(name: str, toy: dict, temporal_module) -> None:
    knobs = toy["module"]
    clips, frames = toy["clips"], toy["frames"]
    channels = knobs["in_channels"]
    module = build(lambda: temporal_module(**knobs), seed=toy["seed"])
    init_weights(module, norm_bias=0.1)
    for p in module.parameters():
        p.copy_(p.float().double())
    tables = [b for n, b in module.named_buffers() if n.endswith("pos_encoder.pe")]
    assert len(tables) == knobs["num_transformer_block"] * knobs["num_attention_blocks"]
    exact = exact_table(frames, channels)
    for table in tables:
        assert table.shape == (1, frames, channels), table.shape
        gap = (table[0] - exact).abs().max().item()
        assert gap < 1e-6, f"upstream's float32 table is {gap:e} from the float64 one"

    torch.manual_seed(toy["seed"] + 1)
    h, w = toy["size"]
    x = torch.randn(clips * frames, channels, h, w, dtype=torch.float64)
    y = run(module, x, clips, frames)
    assert y.shape == x.shape, y.shape
    stored = weights(module)

    for table in tables:
        table.copy_(exact.unsqueeze(0))
    exact_y = run(module, x, clips, frames)
    print(f"{name}: float32 tables move the answer by {(exact_y - y).abs().max().item():.2e}")

    io = {"x": x, "y": y, "exact_y": exact_y, "exact_pe": exact}
    io = {f"io.{k}": v.contiguous() for k, v in io.items()}
    write(OUT / f"{name}.safetensors", stored, io)
    print(name, shapes(io))
    print(len(stored), "weights")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--upstream",
        type=pathlib.Path,
        required=True,
        help="a Video-Depth-Anything checkout at 4f5ae23",
    )
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream.resolve()))
    from video_depth_anything.motion_module.motion_module import TemporalModule

    for name, toy in TOYS.items():
        make_toy(name, toy, TemporalModule)


if __name__ == "__main__":
    main()
