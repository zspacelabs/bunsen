"""Generate Video-Depth-Anything's toy fixtures: seeded upstream `TemporalModule`s, a seeded
upstream `VideoDepthAnything`, and their answers.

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

`video_depth_anything_toy.pth`, `video_depth_anything_toy.safetensors`
    A whole upstream `VideoDepthAnything` (`video_depth_anything/video_depth.py`): a toy
    `DINOv2` encoder (upstream's `DinoVisionTransformer` as its `DINOv2` builds one, layer
    scale, `interpolate_offset` 0.1, on 28x28 images in 14x14 patches: a 2x2 position
    table; 16 wide, five blocks of two heads, tapped after blocks 0, 1, 3 and 4) under its
    `DPTHeadTemporal` (`out_channels` `[8, 16, 32, 32]`, 32 `features`, a 3-frame window;
    its four motion modules as upstream builds them, 8 heads and 32 groups). Every weight
    seeded as above, the position table unit-normal (so its resampling shows), and the
    head's last conv (`output_conv2.2`) made non-negative, so the final `ReLU`s pass every
    pixel and every depth is compared. The `.pth` is the model's state dict in float32, as
    `torch.save` writes upstream's checkpoints (`pretrained.*`, `head.*`; the mask token,
    the coarsest refine block's never-run `resConfUnit1` and the `pos_encoder.pe` buffers
    included). The `.safetensors` holds its answers, in float64, on 2 clips of 3 frames,
    `[6, 3, 28, 42]` clip-major (upstream's `[2, 3, 3, 28, 42]` flattened): a 2x3 patch
    grid, not square and not the table's, so the table is resampled (`scale_factor` `(2.1 /
    2, 3.1 / 2)`), and the stride-2 reassemble takes the 2 rows to 1. `io.images`;
    `io.tap_{i}`, each tapped block's patch tokens through the final norm, as maps (the
    head's input, its class token dropped); `io.reassembled_{i}`, the head's projected and
    resized levels; `io.depth` `[6, 1, 28, 42]`, the model's depth; and each again as
    `io.exact_{name}`, the same run with the position table resampled in float64 (upstream
    resamples it in float32 whatever the model's dtype: `interpolate_pos_encoding`'s
    `.float()`) and each motion module's tables computed in float64, the float64 check's
    reference.

`video_depth_anything_stream_toy.safetensors`
    The same model through upstream's streaming mode (`video_depth_anything/
    video_depth_stream.py`): its weights the `.pth`'s (checked against it, name by name, the
    position tables aside), its four motion modules at the streaming mode's window of 32
    frames (`INFER_LEN`; their tables computed in float64). `infer_video_depth_one(frame,
    device="cpu", fp32=True)` runs on 44 frames in turn, past upstream's `gap` (41), so the
    second entry of its cache list moves off the first frame's copies for the last two. Each
    frame's model input is handed to it as its transform's output (the transform stubbed), a
    `[3, 28, 42]` mix of five seeded bases, `bases[k % 5] + (k / 16) · bases[(k + 2) % 5]` for
    frame `k`; each source frame is blank, 20x30, the size each depth map is resized to
    (bilinear, corner-aligned). The run is float64 throughout, as the model toy's `exact_*`
    run: the position table resampled and the head's last convs fed in float64. It holds
    `io.bases` `[5, 3, 28, 42]` and `io.maps` `[44, 20, 30]`, the frames' depth maps, in
    float64.

Run from the repository root, with a checkout of the upstream repository at 4f5ae23 (its
`video_depth_anything/` and `utils/`, and `LICENSE`):

    /media/Data/bunsen-tmp/stackD/sd-depth-card/venv/bin/python -I \
        validation/tools/gen_video_depth_anything_toy_fixtures.py --upstream UPSTREAM

Upstream imports xFormers when it can; the venv has none, so the module takes its plain
attention path (`_attention`: `baddbmm`, softmax, `bmm`), as does `DINOv2`'s
`MemEffAttention`. `video_depth.py` and `video_depth_stream.py` import OpenCV and
torchvision (`video_depth.py` tqdm too) for their video inference, and `dpt_temporal.py`
easydict. The head runs its last convs on `out.float()`, to
leave fp16 autocast; the float64 toy feeds them the same interpolate in float64 instead (a
hook), so nothing rounds to float32.

Pinned versions used to produce the committed fixtures: Video-Depth-Anything 4f5ae23,
torch 2.15.0+cpu, einops 0.8.2, easydict 1.15, safetensors 0.8.0.
"""

import argparse
import functools
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from toy_fixture import (  # noqa: E402
    TESTDATA,
    Capture,
    build,
    init_weights,
    shapes,
    weights,
    write,
)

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


# The whole model's toy: its encoder, its taps and head, its input.
MODEL_TOY = dict(
    encoder=dict(
        img_size=28,
        patch_size=14,
        embed_dim=16,
        depth=5,
        num_heads=2,
        mlp_ratio=4,
        init_values=1.0,
        ffn_layer="mlp",
        block_chunks=0,
        num_register_tokens=0,
        interpolate_antialias=False,
        interpolate_offset=0.1,
    ),
    taps=[0, 1, 3, 4],
    features=32,
    out_channels=[8, 16, 32, 32],
    clips=2,
    frames=3,
    size=(28, 42),
    seed=1201,
)


def toy_model(toy: dict):
    """Upstream's `VideoDepthAnything` of `toy`'s geometry: its own `__init__` builds only
    the four released encoders, so the toy sets the same attributes on a toy encoder."""
    from video_depth_anything.dinov2 import DinoVisionTransformer
    from video_depth_anything.dinov2_layers import MemEffAttention
    from video_depth_anything.dinov2_layers import NestedTensorBlock as Block
    from video_depth_anything.dpt_temporal import DPTHeadTemporal
    from video_depth_anything.video_depth import VideoDepthAnything

    class ToyVideoDepthAnything(VideoDepthAnything):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.intermediate_layer_idx = {"toy": toy["taps"]}
            self.encoder = "toy"
            self.pretrained = DinoVisionTransformer(
                block_fn=functools.partial(Block, attn_class=MemEffAttention),
                **toy["encoder"],
            )
            self.head = DPTHeadTemporal(
                self.pretrained.embed_dim,
                toy["features"],
                False,
                out_channels=toy["out_channels"],
                use_clstoken=False,
                num_frames=toy["frames"],
                pe="ape",
            )
            self.metric = False

    return ToyVideoDepthAnything()


def interpolate_pos_encoding_f64(self, x, w, h):
    """`DinoVisionTransformer.interpolate_pos_encoding` without its cast to float32: the table
    resampled in its own dtype, float64 here."""
    npatch = x.shape[1] - 1
    N = self.pos_embed.shape[1] - 1
    if npatch == N and w == h:
        return self.pos_embed
    pos_embed = self.pos_embed
    class_pos_embed = pos_embed[:, 0]
    patch_pos_embed = pos_embed[:, 1:]
    dim = x.shape[-1]
    w0 = w // self.patch_size + self.interpolate_offset
    h0 = h // self.patch_size + self.interpolate_offset
    sqrt_N = math.sqrt(N)
    sx, sy = float(w0) / sqrt_N, float(h0) / sqrt_N
    patch_pos_embed = torch.nn.functional.interpolate(
        patch_pos_embed.reshape(1, int(sqrt_N), int(sqrt_N), dim).permute(0, 3, 1, 2),
        scale_factor=(sx, sy),
        mode="bicubic",
        antialias=self.interpolate_antialias,
    )
    assert int(w0) == patch_pos_embed.shape[-2]
    assert int(h0) == patch_pos_embed.shape[-1]
    patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
    return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1)


def model_answers(model, capture: Capture, images: torch.Tensor, toy: dict) -> dict:
    """The model's taps (as maps), reassembled levels and depth on clip-major `images`, run
    as upstream's `forward` takes a batch of clips."""
    clips, frames = toy["clips"], toy["frames"]
    h, w = images.shape[2:]
    rows, cols = h // 14, w // 14
    depth = model(images.unflatten(0, (clips, frames)))
    out = {"depth": depth.flatten(0, 1).unsqueeze(1)}
    for i, (tokens, _cls) in enumerate(capture.values["features"]):
        n, _, c = tokens.shape
        out[f"tap_{i}"] = tokens.reshape(n, rows, cols, c).permute(0, 3, 1, 2)
    for i in range(len(toy["out_channels"])):
        out[f"reassembled_{i}"] = capture.values[f"reassembled_{i}"]
    return out


@torch.no_grad()
def seeded_model(toy: dict):
    """The toy's upstream model, its weights seeded as the docs say and rounded to float32."""
    model = build(lambda: toy_model(toy), seed=toy["seed"])
    init_weights(model, norm_bias=0.1)
    torch.manual_seed(toy["seed"] + 1)
    model.pretrained.pos_embed.copy_(torch.randn_like(model.pretrained.pos_embed))
    model.head.scratch.output_conv2[2].weight.abs_()
    model.head.scratch.output_conv2[2].bias.abs_()
    for p in model.parameters():
        p.copy_(p.float().double())
    return model


def float64_head(model, capture: Capture) -> None:
    """Feeds the head's last convs its own interpolate of `output_conv1`'s output, in float64:
    the head runs them on `out.float()`, to leave fp16 autocast, the identity in a float32 run
    and a rounding in a float64 one."""
    capture.output("output_conv1", model.head.scratch.output_conv1)
    model.head.scratch.output_conv2.register_forward_pre_hook(
        lambda _m, args: (
            torch.nn.functional.interpolate(
                capture.values["output_conv1"],
                size=args[0].shape[2:],
                mode="bilinear",
                align_corners=True,
            ),
        )
    )


@torch.no_grad()
def make_model_toy(name: str, toy: dict) -> None:
    from video_depth_anything.dinov2 import DinoVisionTransformer

    model = seeded_model(toy)
    frames, tables = toy["frames"], []
    for n, b in model.named_buffers():
        if n.endswith("pos_encoder.pe"):
            tables.append(b)
    assert len(tables) == 4 * 2, len(tables)

    capture = Capture()
    model.head.register_forward_pre_hook(
        lambda _m, args: capture.values.__setitem__("features", args[0])
    )
    float64_head(model, capture)
    for i, layer in enumerate(model.head.resize_layers):
        capture.output(f"reassembled_{i}", layer)

    torch.manual_seed(toy["seed"] + 2)
    clips, (h, w) = toy["clips"], toy["size"]
    images = torch.randn(clips * frames, 3, h, w, dtype=torch.float64)
    io = {"images": images, **model_answers(model, capture, images, toy)}
    assert io["depth"].shape == (clips * frames, 1, h, w), io["depth"].shape
    assert io["depth"].min() > 0, "a positive map: every depth compared"
    stored = weights(model)

    # The same run with the position table resampled, and the motion modules' tables
    # computed, in float64.
    for table in tables:
        table.copy_(exact_table(frames, table.shape[-1]).unsqueeze(0))
    resample = DinoVisionTransformer.interpolate_pos_encoding
    DinoVisionTransformer.interpolate_pos_encoding = interpolate_pos_encoding_f64
    try:
        exact = model_answers(model, capture, images, toy)
    finally:
        DinoVisionTransformer.interpolate_pos_encoding = resample
    print(
        f"{name}: float32 resampling and tables move the depth by "
        f"{(exact['depth'] - io['depth']).abs().max().item():.2e}"
    )
    io.update({f"exact_{k}": v for k, v in exact.items()})
    io = {f"io.{k}": v.contiguous() for k, v in io.items()}

    assert "pretrained.mask_token" in stored
    assert "head.scratch.refinenet4.resConfUnit1.conv1.weight" in stored
    torch.save(stored, OUT / f"{name}.pth")
    write(OUT / f"{name}.safetensors", io)
    print(name, shapes(io))
    print(len(stored), "weights")


# The streaming toy: the whole model's toy at upstream's streaming window, its stream's frames,
# the frames' sources' size, and the bases they are mixed from.
STREAM_TOY = dict(MODEL_TOY, frames=32, stream=44, source=(20, 30), bases=5)


def stream_frame(bases: torch.Tensor, k: int) -> torch.Tensor:
    """The stream's frame `k`: `bases[k % n] + (k / 16) · bases[(k + 2) % n]`, its weight exact
    in binary, so the frame is the same float64 values wherever it is computed this way."""
    n = bases.shape[0]
    return bases[k % n] + bases[(k + 2) % n] * (k / 16)


@torch.no_grad()
def make_stream_toy(name: str, toy: dict, committed: pathlib.Path) -> None:
    """The whole model's toy at a 32-frame window, through upstream's streaming mode."""
    import video_depth_anything.video_depth_stream as vds
    from video_depth_anything.dinov2 import DinoVisionTransformer

    model = seeded_model(toy)
    state = model.state_dict()
    stored = torch.load(committed, map_location="cpu", weights_only=True)
    assert state.keys() == stored.keys(), "the stream toy's names are the model toy's"
    for k, v in stored.items():
        if not k.endswith("pos_encoder.pe"):
            assert torch.equal(state[k], v.double()), f"{k}: not the committed toy's"

    class ToyStream(vds.VideoDepthAnything):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.intermediate_layer_idx = model.intermediate_layer_idx
            self.encoder = model.encoder
            self.pretrained = model.pretrained
            self.head = model.head
            self.transform = None
            self.frame_id_list = []
            self.frame_cache_list = []
            self.gap = (vds.INFER_LEN - vds.OVERLAP) * 2 - 1 - (vds.OVERLAP - vds.INTERP_LEN)
            assert self.gap == 41
            self.id = -1

    stream = ToyStream().eval()
    assert vds.INFER_LEN == toy["frames"]
    for n, b in stream.named_buffers():
        if n.endswith("pos_encoder.pe"):
            b.copy_(exact_table(toy["frames"], b.shape[-1]).unsqueeze(0))
    capture = Capture()
    float64_head(stream, capture)

    # The frames: the bases' mixes, handed to `infer_video_depth_one` as its transform's
    # output (its transform stubbed), each with a blank source frame of the source's size.
    torch.manual_seed(toy["seed"] + 3)
    h, w = toy["size"]
    bases = torch.randn(toy["bases"], 3, h, w, dtype=torch.float64)
    inputs = [stream_frame(bases, k).numpy() for k in range(toy["stream"])]
    compose = vds.Compose
    vds.Compose = lambda _transforms: (lambda _sample: {"image": inputs.pop(0)})
    resample = DinoVisionTransformer.interpolate_pos_encoding
    DinoVisionTransformer.interpolate_pos_encoding = interpolate_pos_encoding_f64
    try:
        source = np.zeros((*toy["source"], 3), dtype=np.uint8)
        maps = [
            torch.from_numpy(stream.infer_video_depth_one(source, device="cpu", fp32=True))
            for _ in range(toy["stream"])
        ]
    finally:
        vds.Compose = compose
        DinoVisionTransformer.interpolate_pos_encoding = resample
    assert not inputs
    # Past the gap: the list holds 42 caches, its second the frame 41 before the next.
    assert len(stream.frame_cache_list) == stream.gap + 1, len(stream.frame_cache_list)
    assert stream.frame_id_list[1] == toy["stream"] - stream.gap, stream.frame_id_list[:3]
    maps = torch.stack(maps)
    assert maps.dtype == torch.float64 and maps.shape == (toy["stream"], *toy["source"])
    assert maps.min() > 0, "a positive map: every depth compared"
    print(f"{name}: depths {float(maps.min()):.4f} to {float(maps.max()):.4f}")
    io = {"io.bases": bases.contiguous(), "io.maps": maps.contiguous()}
    write(OUT / f"{name}.safetensors", io)
    print(name, shapes(io))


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
    make_model_toy("video_depth_anything_toy", MODEL_TOY)
    make_stream_toy(
        "video_depth_anything_stream_toy",
        STREAM_TOY,
        OUT / "video_depth_anything_toy.pth",
    )


if __name__ == "__main__":
    main()
