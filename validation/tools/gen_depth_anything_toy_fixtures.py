"""Generate the depth_anything kit's toy fixtures: a tiny seeded `transformers`
`DepthAnythingForDepthEstimation` and its answers, with a relative head and with a metric one.

The toy is `transformers`' own `DepthAnythingForDepthEstimation` (a `Dinov2Backbone`, the DPT
neck and the relative depth head), on 56x56 images in 14x14 patches (a 4x4 position table),
16 wide, five layers of two heads, tapped after layers 1, 2, 4 and 5 (`out_indices`
`[1, 2, 4, 5]`, the stage after the stem: bunsen's layers 0, 1, 3 and 4), its taps normed
(`apply_layernorm`); the neck reassembles them by `[4, 2, 1, 0.5]` to 4, 6, 8 and 12 channels
and fuses them at 8; the head is `8 -> 4 -> 6 -> 1`, relative (`ReLU`, `max_depth` 1). The
metric toy is the same model, the same weights, with a metric head (`Sigmoid`, times `max_depth`
20).

It is built in float64 on the CPU with eager attention and seeded weights: every norm's gain
and shift random (so a misplaced norm shows), the position table unit-normal (so its
resampling shows), and, in the relative toy, the head's last conv (`conv3`) made non-negative,
so that the final `ReLU` passes every pixel and every depth is compared (the metric toy's
sigmoid passes every pixel as it is, on both sides of its midpoint). The weights are rounded to
float32 before the run, so the answers are float64 computations on exactly the stored weights.

It runs on a two-image `[2, 3, 42, 70]` batch: a 3x5 patch grid, not square and not the
table's, so the position table is resampled (`interpolate(size=(3, 5), bicubic)`), and the
stride-2 reassemble takes the odd 3 rows to 2.

Outputs, under `crates/public/bunsen/testdata/depth_anything/`:

`depth_anything_toy.safetensors`
    - the toy's weights, in float32, under the names the Hub's `-hf` checkpoints hold
      (`backbone.encoder.layer.{i}.attention.attention.{query,key,value}`,
      `.attention.output.dense`: the names `transformers` 5 renames on load, which the
      generator checks by loading the file back through `from_pretrained`), `mask_token` and
      the coarsest fusion layer's never-run `residual_layer1` included;
    - `io.images` `[2, 3, 42, 70]`; `io.tap_{i}` `[2, 16, 3, 5]`, each tapped layer's patch
      tokens through the final norm, as a map (the neck's input, its class token dropped);
      `io.reassembled_{i}`, the reassemble stage's outputs (`[2, 4, 12, 20]`,
      `[2, 6, 6, 10]`, `[2, 8, 3, 5]`, `[2, 12, 2, 3]`); `io.depth` `[2, 1, 42, 70]`, the
      predicted depth; and each again as `io.exact_{name}`, the same run with the position
      table resampled in float64 (`transformers` resamples it in float32 whatever the model's
      dtype: `interpolate_pos_encoding`'s `.to(torch.float32)`), the float64 check's
      reference; all in float64.
`depth_anything_toy.config.json`
    The toy's `config.json`, as `save_pretrained` writes it.
`depth_anything_metric_toy.safetensors`, `depth_anything_metric_toy.config.json`
    The metric toy's, the same.

Run from the repository root:

    /media/Data/bunsen-tmp/stackD/sd-depth-card/venv/bin/python -I \
        validation/tools/gen_depth_anything_toy_fixtures.py

Pinned versions used to produce the committed fixture: transformers 5.22.1, torch 2.15.0+cpu,
safetensors 0.8.0.
"""

import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation  # noqa: E402
from transformers.models.dinov2.modeling_dinov2 import Dinov2Embeddings  # noqa: E402

from toy_fixture import (  # noqa: E402
    TESTDATA,
    build,
    init_weights,
    shapes,
    write,
    write_config_json,
)

OUT = TESTDATA / "depth_anything"

BACKBONE = dict(
    model_type="dinov2",
    hidden_size=16,
    num_hidden_layers=5,
    num_attention_heads=2,
    mlp_ratio=4,
    image_size=56,
    patch_size=14,
    out_indices=[1, 2, 4, 5],
    apply_layernorm=True,
    reshape_hidden_states=False,
)

CONFIG = dict(
    backbone_config=BACKBONE,
    patch_size=14,
    reassemble_hidden_size=16,
    reassemble_factors=[4, 2, 1, 0.5],
    neck_hidden_sizes=[4, 6, 8, 12],
    fusion_hidden_size=8,
    head_hidden_size=6,
    depth_estimation_type="relative",
)

IMAGES = (2, 3, 42, 70)

# transformers 5's `Dinov2Model` renames the Hub's attention names on load
# (`conversion_mapping.py`); the fixture holds the Hub's.
HUB_NAMES = [
    (".attention.q_proj.", ".attention.attention.query."),
    (".attention.k_proj.", ".attention.attention.key."),
    (".attention.v_proj.", ".attention.attention.value."),
    (".attention.o_proj.", ".attention.output.dense."),
]


def hub_name(name: str) -> str:
    """A state-dict name as the Hub's checkpoints write it."""
    for new, old in HUB_NAMES:
        name = name.replace(new, old)
    return name


def answers(captured: dict, depth: torch.Tensor) -> dict:
    """A run's answers: each tapped layer's patch tokens as a map (the neck's input, its class
    token dropped), the reassembled levels, and the depth."""
    rows, cols = IMAGES[2] // 14, IMAGES[3] // 14
    out = {"depth": depth}
    for i, hidden in enumerate(captured["hidden"]):
        b, _, c = hidden.shape
        out[f"tap_{i}"] = hidden[:, 1:].reshape(b, rows, cols, c).permute(0, 3, 1, 2)
    for i, level in enumerate(captured["reassembled"]):
        out[f"reassembled_{i}"] = level
    return out


def interpolate_pos_encoding_f64(self, embeddings, height, width):
    """`Dinov2Embeddings.interpolate_pos_encoding` without its casts to float32: the table
    resampled in its own dtype, float64 here."""
    num_patches = embeddings.shape[1] - 1
    num_positions = self.position_embeddings.shape[1] - 1
    if num_patches == num_positions and height == width:
        return self.position_embeddings
    class_pos_embed = self.position_embeddings[:, :1]
    patch_pos_embed = self.position_embeddings[:, 1:]
    dim = embeddings.shape[-1]
    patch_height, patch_width = self.patch_embeddings.patch_size
    side = int(num_positions**0.5)
    patch_pos_embed = patch_pos_embed.reshape(1, side, side, dim).permute(0, 3, 1, 2)
    patch_pos_embed = torch.nn.functional.interpolate(
        patch_pos_embed,
        size=(height // patch_height, width // patch_width),
        mode="bicubic",
        align_corners=False,
    )
    patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).reshape(1, -1, dim)
    return torch.cat((class_pos_embed, patch_pos_embed), dim=1)


# Each toy's name and what its config sets beside `CONFIG`.
TOYS = {
    "depth_anything_toy": {},
    "depth_anything_metric_toy": dict(depth_estimation_type="metric", max_depth=20),
}


def make_config(head: dict) -> DepthAnythingConfig:
    config = DepthAnythingConfig(**{**CONFIG, **head})
    config._attn_implementation = "eager"
    config.backbone_config._attn_implementation = "eager"
    return config


@torch.no_grad()
def make_toy(name: str, head: dict):
    """Writes the toy `name`, its head `CONFIG`'s with `head`'s settings."""
    config = make_config(head)
    metric = config.depth_estimation_type == "metric"
    model = build(lambda: DepthAnythingForDepthEstimation(config), seed=4321)
    init_weights(model, norm_bias=0.1)
    torch.manual_seed(99)
    model.backbone.embeddings.position_embeddings.copy_(
        torch.randn_like(model.backbone.embeddings.position_embeddings)
    )
    if not metric:
        model.head.conv3.weight.abs_()
        model.head.conv3.bias.abs_()
    for p in model.parameters():
        p.copy_(p.float().double())

    captured = {}
    model.neck.reassemble_stage.register_forward_hook(
        lambda _m, args, out: captured.update(hidden=args[0], reassembled=out)
    )
    torch.manual_seed(7)
    images = torch.randn(*IMAGES, dtype=torch.float64)
    depth = model(pixel_values=images).predicted_depth.unsqueeze(1)
    assert depth.shape == (2, 1, 42, 70), depth.shape
    assert depth.min() > 0, "a positive map: every depth compared"
    if metric:
        assert depth.max() < config.max_depth, "below the largest depth"
        assert depth.min() < config.max_depth / 2 < depth.max(), "both sides of the sigmoid"
    io = {"images": images, **answers(captured, depth)}

    # The same run with the position table resampled in float64.
    resample = Dinov2Embeddings.interpolate_pos_encoding
    Dinov2Embeddings.interpolate_pos_encoding = interpolate_pos_encoding_f64
    try:
        exact = model(pixel_values=images).predicted_depth.unsqueeze(1)
    finally:
        Dinov2Embeddings.interpolate_pos_encoding = resample
    io.update({f"exact_{k}": v for k, v in answers(captured, exact).items()})
    io = {f"io.{k}": v.contiguous() for k, v in io.items()}

    tensors = {hub_name(k): v.float().contiguous() for k, v in model.state_dict().items()}
    assert "backbone.embeddings.mask_token" in tensors
    assert "backbone.encoder.layer.0.attention.attention.query.weight" in tensors

    # The Hub's names load back through `from_pretrained`, every tensor used, to the same depth.
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        save_file(tensors, tmp / "model.safetensors", metadata={"format": "pt"})
        write_config_json(tmp / "config.json", config, ["DepthAnythingForDepthEstimation"])
        back, info = DepthAnythingForDepthEstimation.from_pretrained(
            tmp, output_loading_info=True, attn_implementation="eager"
        )
        assert not any(info.values()), info
        back = back.to(torch.float64).eval()
        again = back(pixel_values=images).predicted_depth.unsqueeze(1)
        assert torch.equal(again, depth), (again - depth).abs().max()

    write(OUT / f"{name}.safetensors", tensors, io)
    write_config_json(OUT / f"{name}.config.json", config, ["DepthAnythingForDepthEstimation"])
    print(name, shapes(io))
    print(len(tensors), "weights")


def main():
    for name, head in TOYS.items():
        make_toy(name, head)


if __name__ == "__main__":
    main()
