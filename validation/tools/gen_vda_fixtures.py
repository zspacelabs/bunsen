#!/usr/bin/env python3
"""Generate the Video Depth Anything validation fixtures: the reference's answers on the clip.

The reference is upstream Video-Depth-Anything's own code (`DepthAnything/Video-Depth-Anything`
at 4f5ae23, Apache-2.0): its `VideoDepthAnything` model and its `infer_video_depth`. It writes the
fixtures `depth-model-validation` checks the `depth_anything` kit's Video Depth Anything rows
against (the family `depth::dense_prediction::depth_anything`, `video`'s checks).

Reads the plan `depth-fixture-plan` writes (`depth-model-validation`'s docs): each row's
checkpoint (a `.pth` state dict) in bunsen's cache, its stated geometry, its eval transform, and
the committed CC0 clip of `crates/dev/bunsen-test-images` (`calle_morelos.webm`: 50 frames of
640x360). The plan holds other rows too; this script takes the rows of its family
(`"family": "video_depth_anything"`) alone.

The clip's frames are extracted once with ffmpeg into the plan's `frames_dir`, in the cache
(`frame_0000.png` on, 8-bit RGB: `EXTRACT`), and read from there by Pillow, as bunsen's frame
directory source reads them; a directory already holding the clip's frames is kept. Each frame's
pixels' SHA-256 (of its `[360, 640, 3]` uint8 array's bytes) goes in every fixture, so a test
reads the same frames or says so.

Per row, the upstream model is built from the row's encoder (`vits`, `vitb` or `vitl`, from the
stated geometry's encoder width), with `run.py`'s `model_configs` widths and `metric` for a
metric row (a `MetricRelu` output); the geometry must be upstream's for it (`check_geometry`),
and the eval transform `infer_video_depth`'s (`STATED`). The checkpoint loads strictly
(`load_state_dict(strict=True)`). Then `infer_video_depth(frames, 30, input_size=518,
device="cpu", fp32=True)` runs on the clip's 50 frames, as upstream reads them (RGB uint8): three
windows of 32 frames stepping 22, the keyframes re-fed, the last window filled, every window's
depth resized to the clip's size and stitched (aligned by least squares for a relative row, not
for a metric one). Its first window is captured as it runs (`model.forward`'s first call): the
preprocessed input `[1, 32, 3, h, w]` (518x924 here: each side at least 518 and a multiple of
14) and the model's depth `[1, 32, h, w]`. Two checks' answers follow:

- the model check, of the first window's depth: `window_stats` (float32 `[32, 4]`): each frame's
  mean, standard deviation (population), least and greatest value; `window_blocks` (float32
  `[32, 8, 8]`): each frame's mean over an 8x8 grid of blocks (`adaptive_avg_pool2d`);
- the video check, of the clip's stitched depth `[50, 360, 640]`: `video_stats` (float32
  `[50, 3]`): each frame's mean, least and greatest value; `video_samples` (float32
  `[50, 32, 32]`): each frame at a `32x32` grid of pixels, row `(i * (H - 1) + 15) // 31` and
  column `(j * (W - 1) + 15) // 31` for `i, j` in `0..32` (the corners included).

The stream check is upstream's streaming mode (`video_depth_anything/video_depth_stream.py`, as
`run_streaming.py` drives it): its `VideoDepthAnything` (no `metric` flag: the streaming mode
never aligns) loads the same checkpoint strictly, and `infer_video_depth_one(frame,
input_size=518, device="cpu", fp32=True)` runs on each of the clip's 50 frames in turn. Each call
runs the encoder on its frame alone and the head with the frame attentions' cached inputs of 31
earlier frames (the first frame, the entry after it, the last 29: upstream's window of 32), the
first frame's cache standing in for the frames before it; past upstream's `gap` (41) the entry
after the first moves on, one frame per call. Each frame's depth is resized to the clip's size,
not aligned and not blended. Its answers, in the row's stream fixture (the plan's
`stream_fixture`): `stream_stats` (float32 `[50, 3]`) and `stream_samples` (float32 `[50, 32,
32]`), as the video check's. Its metadata holds the row, the clip and its frames' digests and
size, the model's input size, the encoder and `metric`, the window, the gap and grid, and the
versions below.

`--checks` picks the checks to run: `clip` (the model and video checks, the row's `fixture`),
`stream` (the stream check, its `stream_fixture`), or both, the default.

The window's input `window` (`[32, 3, h, w]` float32) is written to the plan's `inputs` path,
in the cache: local, never committed, as it is pixels. Every row's must be the same.

The float32 window is checked against a float64 run of the same model on the same input
(`F64_AGREE`): the model in float64, its position table resampled in float64 and its last convs
fed the head's own interpolate in float64 (upstream casts both to float32: the toy generator's
hooks, `gen_video_depth_anything_toy_fixtures.py`). The worst gap over the window's peak is the
fixture's `f64_agree`.

Its safetensors metadata holds the row, the input key and the window input's SHA-256 (of its
float32 bytes) and size, the clip and its frames' digests and size, the encoder and `metric`,
the window, blocks and grid, the float64 agreement, ffmpeg's version, and the versions below.

Run from the repository root, with a checkout of the upstream repository at 4f5ae23:

    cargo run -q --manifest-path validation/Cargo.toml -p depth-model-validation \\
        --features checkpoints --bin depth-fixture-plan \\
        depth-anything/video-depth-anything-small ... \\
        > /media/Data/bunsen-tmp/stackD/sd-vda-rows/plan-vda.json
    /media/Data/bunsen-tmp/stackD/sd-depth-card/venv/bin/python -I \\
        validation/tools/gen_vda_fixtures.py \\
        /media/Data/bunsen-tmp/stackD/sd-vda-rows/plan-vda.json --upstream UPSTREAM \\
        [--checks clip stream]

The venv is the Depth Anything generators' (`gen_depth_anything_fixtures.py`), with `einops`,
`easydict`, `opencv-python-headless` and `tqdm` for upstream's imports; no xFormers, so upstream
takes its plain attention path. `ffmpeg` is on `PATH`. The reference runs on the CPU, where
Video-Depth-Anything-Large's window (its 32 frames' encoder at once, attention materialized)
fits in memory at the clip's size.

Pinned versions used to produce the committed fixtures: Video-Depth-Anything 4f5ae23,
torch 2.15.0+cpu, torchvision 0.29.2+cpu, opencv-python-headless 5.1.0.95, numpy 2.5.4,
einops 0.8.2, easydict 1.15, tqdm 4.70.2, Pillow 13.0.0, safetensors 0.8.0, ffmpeg 8.0.1,
Python 3.14.
"""

import argparse
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import PIL  # noqa: E402
import safetensors  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from gen_video_depth_anything_toy_fixtures import interpolate_pos_encoding_f64  # noqa: E402

# The plan's rows of this generator.
FAMILY = "video_depth_anything"

# Upstream's commit.
UPSTREAM = "4f5ae23"

# The model check's window: upstream's `INFER_LEN`.
WINDOW = 32

# The model check's frames are averaged over a grid of blocks of this side.
BLOCKS = 8

# The video check's frames are sampled on a grid of this side.
GRID = 32

# The frame rate `infer_video_depth` is handed (it returns it, and uses it for nothing else).
FPS = 30

# Upstream's streaming `gap`: `(INFER_LEN - OVERLAP) * 2 - 1 - (OVERLAP - INTERP_LEN)`.
STREAM_GAP = 41

# The checks `--checks` picks from: the model and video checks, and the stream check.
CHECKS = ("clip", "stream")

# The float32 window agrees with the float64 one within this, over the window's peak.
F64_AGREE = 5e-4

# ffmpeg's extraction of the clip's frames: every frame, in order, to 8-bit RGB PNG files.
EXTRACT = [
    "-map",
    "0:v:0",
    "-fps_mode",
    "passthrough",
    "-pix_fmt",
    "rgb24",
    "-start_number",
    "0",
]

# `run.py`'s `model_configs`, by encoder, and the encoders by width.
MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}
ENCODERS = {384: "vits", 768: "vitb", 1024: "vitl"}

# The transform bunsen's rows state for `infer_video_depth`'s.
STATED = {
    "channels": 3,
    "size": [518, 518],
    "interpolation": "BicubicUnaliased",
    "crop_pct": 1.0,
    "crop_mode": {"FitMultiple": {"multiple": 14, "rule": "LowerBound"}},
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def close(a, b) -> bool:
    """Whether two JSON values are equal, their numbers to float32's precision."""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-6 * max(1.0, abs(b))
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    return a == b


def check_transform(t: dict) -> None:
    """Refuses a plan transform other than `STATED`, or one that pads."""
    given = {k: t.get(k) for k in STATED}
    if not close(given, STATED) or t.get("pad_fill") or t.get("pad_multiple"):
        raise SystemExit(f"not infer_video_depth's transform: {t}")


def check_geometry(row: str, g: dict, vd) -> tuple:
    """The row's upstream encoder and `metric`, from its stated geometry, which must be upstream's
    `VideoDepthAnything` for them: the encoder's DINOv2 (518, patch 14, layer scale, its width,
    depth and heads), its taps, `model_configs`' widths, the 32-frame window, DINOv2's position
    table resampling (offset 0.1), the normed taps, and a ReLU head."""
    enc = g["encoder"]
    encoder = ENCODERS[enc["embed_dim"]]
    config = MODEL_CONFIGS[encoder]
    dinov2 = {"vits": (12, 6), "vitb": (12, 12), "vitl": (24, 16)}[encoder]
    expected = {
        "image_size": 518,
        "patch_size": 14,
        "layer_scale": True,
        "class_token": True,
        "num_classes": 0,
        "mlp_ratio": 4.0,
        "depth": dinov2[0],
        "num_heads": dinov2[1],
        "norm": {"Layer": {"d_model": 0, "epsilon": 1e-6, "bias": True}},
    }
    for k, v in expected.items():
        assert close(enc[k], v), (row, k, enc[k], v)
    taps = {"vits": [2, 5, 8, 11], "vitb": [2, 5, 8, 11], "vitl": [4, 11, 17, 23]}[encoder]
    assert g["taps"] == taps, (row, g["taps"])
    assert g["neck_hidden_sizes"] == config["out_channels"], row
    assert g["fusion_hidden_size"] == config["features"], row
    assert g["temporal"] == {"frames": vd.INFER_LEN} and vd.INFER_LEN == WINDOW, row
    assert close(g["pos_resample"], {"ScaleOffset": {"offset": 0.1}}), row
    assert g["norm_taps"] and g["head_hidden_size"] == 32, row
    assert g["output"] in ("Relative", "MetricRelu"), (row, g["output"])
    return encoder, g["output"] == "MetricRelu"


def extract_frames(clip: dict, frames_dir: pathlib.Path) -> None:
    """The clip's frames, extracted by ffmpeg into `frames_dir`, unless it holds them already."""
    if frames_dir.is_dir() and len(sorted(frames_dir.glob("frame_*.png"))) == clip["frames"]:
        return
    tmp = frames_dir.with_name(frames_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    subprocess.run(
        [
            *("ffmpeg", "-v", "error", "-nostdin", "-i", clip["path"]),
            *EXTRACT,
            str(tmp / "frame_%04d.png"),
        ],
        check=True,
    )
    shutil.rmtree(frames_dir, ignore_errors=True)
    tmp.rename(frames_dir)
    print("extracted", clip["frames"], "frames to", frames_dir)


def read_frames(clip: dict, frames_dir: pathlib.Path) -> np.ndarray:
    """The clip's frames from `frames_dir`, in name order, as Pillow decodes them: `[frames, H, W,
    3]` uint8 RGB."""
    paths = sorted(frames_dir.glob("frame_*.png"))
    assert len(paths) == clip["frames"], (frames_dir, len(paths))
    frames = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths])
    assert frames.shape == (clip["frames"], clip["height"], clip["width"], 3), frames.shape
    return frames


def ffmpeg_version() -> str:
    out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True)
    return out.stdout.split("\n")[0].split(" ")[2]


def load_model(vd, row: dict, encoder: str, metric: bool):
    """Upstream's model for the row, its checkpoint loaded strictly, in eval mode."""
    model = vd.VideoDepthAnything(**MODEL_CONFIGS[encoder], metric=metric)
    state = torch.load(row["checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()


def load_stream_model(vds, row: dict, encoder: str):
    """Upstream's streaming model for the row, its checkpoint loaded strictly, in eval mode."""
    model = vds.VideoDepthAnything(**MODEL_CONFIGS[encoder])
    assert vds.INFER_LEN == WINDOW and model.gap == STREAM_GAP, (vds.INFER_LEN, model.gap)
    state = torch.load(row["checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()


def stream(vds, row: dict, encoder: str, frames: np.ndarray) -> tuple:
    """The clip's depth through upstream's streaming mode, `[frames, H, W]` float64, one
    `infer_video_depth_one` call per frame; and the model's input size, `[h, w]`."""
    model = load_stream_model(vds, row, encoder)
    sizes = []
    forward_features = model.forward_features

    def capture(x, forward_features=forward_features, sizes=sizes):
        sizes.append(tuple(x.shape))
        return forward_features(x)

    model.forward_features = capture
    depths = [
        model.infer_video_depth_one(frame, input_size=518, device="cpu", fp32=True)
        for frame in frames
    ]
    del model.forward_features
    assert len(sizes) == len(frames) and len(set(sizes)) == 1, sizes
    assert sizes[0][:3] == (1, 1, 3), sizes[0]
    return torch.from_numpy(np.stack(depths)).double(), list(sizes[0][3:])


def stats_and_samples(video: torch.Tensor, clip: dict) -> tuple:
    """A clip's depth's statistics, `[frames, 3]` (each frame's mean, least and greatest value),
    and its samples, `[frames, GRID, GRID]`, on the `GRID`'s pixels."""
    flat = video.flatten(1)
    stats = torch.stack([flat.mean(1), flat.min(1).values, flat.max(1).values], 1)
    rows_, cols = grid(clip["height"]), grid(clip["width"])
    return stats, video[:, rows_][:, :, cols]


def float64_window(model, x: torch.Tensor) -> torch.Tensor:
    """The model's depth on input `x` (`[1, T, 3, h, w]`) in float64: the model cast, the position
    table resampled in float64, and the head's last convs fed its own interpolate in float64."""
    from video_depth_anything.dinov2 import DinoVisionTransformer

    model = model.double()
    head = model.head.scratch
    captured = {}
    hooks = [
        head.output_conv1.register_forward_hook(
            lambda _m, _a, out: captured.__setitem__("conv1", out)
        ),
        head.output_conv2.register_forward_pre_hook(
            lambda _m, args: (
                F.interpolate(
                    captured["conv1"], size=args[0].shape[2:], mode="bilinear", align_corners=True
                ),
            )
        ),
    ]
    resample = DinoVisionTransformer.interpolate_pos_encoding
    DinoVisionTransformer.interpolate_pos_encoding = interpolate_pos_encoding_f64
    try:
        with torch.no_grad():
            depth = model(x.double())
    finally:
        DinoVisionTransformer.interpolate_pos_encoding = resample
        for h in hooks:
            h.remove()
    return depth


def grid(side: int) -> list:
    """The `GRID` sample positions along a side of `side` pixels, corners included."""
    return [(i * (side - 1) + (GRID - 1) // 2) // (GRID - 1) for i in range(GRID)]


def save(path: pathlib.Path, tensors: dict, metadata: dict) -> None:
    """Writes `tensors` (float32) with `metadata` to `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.to(torch.float32).contiguous() for k, v in tensors.items()},
        str(path),
        metadata=metadata,
    )


def main(plan_path: str, upstream: pathlib.Path, checks: list) -> None:
    sys.path.insert(0, str(upstream.resolve()))
    import video_depth_anything.video_depth as vd
    import video_depth_anything.video_depth_stream as vds

    torch.manual_seed(0)
    plan = json.loads(pathlib.Path(plan_path).read_text())
    clip = plan["clip"]
    if sha256(pathlib.Path(clip["path"]).read_bytes()) != clip["sha256"]:
        raise SystemExit(f"{clip['path']}: not the committed clip")
    rows = [r for r in plan["rows"] if r.get("family") == FAMILY]
    if not rows:
        raise SystemExit(f"the plan has no {FAMILY} rows")
    frames_dir = pathlib.Path(rows[0]["frames_dir"])
    assert all(pathlib.Path(r["frames_dir"]) == frames_dir for r in rows)
    extract_frames(clip, frames_dir)
    frames = read_frames(clip, frames_dir)
    frame_sha256 = [sha256(f.tobytes()) for f in frames]
    versions = {
        "upstream": UPSTREAM,
        "torch": torch.__version__,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "safetensors": safetensors.__version__,
        "ffmpeg": ffmpeg_version(),
    }
    windows: dict = {}

    for row in rows:
        check_transform(row["transform"])
        encoder, metric = check_geometry(row["row"], row["geometry"], vd)
        if "clip" in checks:
            clip_checks(vd, row, encoder, metric, frames, clip, frame_sha256, versions, windows)
        if "stream" in checks:
            stream_check(vds, row, encoder, metric, frames, clip, frame_sha256, versions)


def stream_check(
    vds,
    row: dict,
    encoder: str,
    metric: bool,
    frames: np.ndarray,
    clip: dict,
    frame_sha256: list,
    versions: dict,
) -> None:
    """The row's stream check: the clip through upstream's streaming mode, its answers written
    to the row's `stream_fixture`."""
    video, input_hw = stream(vds, row, encoder, frames)
    assert video.shape == (clip["frames"], clip["height"], clip["width"]), video.shape
    stats, samples = stats_and_samples(video, clip)
    metadata = {
        "row": row["row"],
        "clip": json.dumps({"stem": clip["stem"], "sha256": clip["sha256"]}),
        "frame_sha256": json.dumps(frame_sha256),
        "frame_hw": json.dumps([clip["height"], clip["width"]]),
        "input_hw": json.dumps(input_hw),
        "encoder": json.dumps(encoder),
        "metric": json.dumps(metric),
        "window": str(WINDOW),
        "gap": str(STREAM_GAP),
        "grid": str(GRID),
        **versions,
    }
    path = pathlib.Path(row["stream_fixture"])
    save(path, {"stream_stats": stats, "stream_samples": samples}, metadata)
    print(
        f"{row['row']} {path.name}: stream {tuple(video.shape)} at {input_hw} mean"
        f" {float(video.mean()):.4f}, {float(video.min()):.4f} to {float(video.max()):.4f}"
    )


def clip_checks(
    vd,
    row: dict,
    encoder: str,
    metric: bool,
    frames: np.ndarray,
    clip: dict,
    frame_sha256: list,
    versions: dict,
    windows: dict,
) -> None:
    """The row's model and video checks: the clip through `infer_video_depth`, its first window
    captured; their answers written to the row's `fixture`, the window input to its `inputs`."""
    model = load_model(vd, row, encoder, metric)

    calls = []
    forward = model.forward

    def capture(x, forward=forward, calls=calls):
        depth = forward(x)
        if not calls:
            calls.append((x.detach().clone(), depth.detach().clone()))
        return depth

    model.forward = capture
    video, _ = model.infer_video_depth(frames, FPS, input_size=518, device="cpu", fp32=True)
    del model.forward
    [(x, window)] = calls
    assert x.shape[:3] == (1, WINDOW, 3) and window.shape[:2] == (1, WINDOW), x.shape
    x, window = x[0].float(), window[0].double()
    video = torch.from_numpy(video).double()
    assert video.shape == (clip["frames"], clip["height"], clip["width"]), video.shape

    key = row["input_key"]
    if key in windows:
        assert torch.equal(x, windows[key][0]), row["row"]
    else:
        save(pathlib.Path(row["inputs"]), {"window": x}, {"input_key": key, **versions})
        windows[key] = (x, sha256(x.contiguous().numpy().tobytes()))
        print("inputs", key, tuple(x.shape), row["inputs"])

    exact = float64_window(model, x[None])[0]
    window_peak = float(window.max())
    f64_agree = float((window - exact).abs().max()) / float(exact.max())
    assert f64_agree < F64_AGREE, (row["row"], f64_agree)

    flat = window.flatten(1)
    video_stats, video_samples = stats_and_samples(video, clip)
    tensors = {
        "window_stats": torch.stack(
            [flat.mean(1), flat.std(1, correction=0), flat.min(1).values, flat.max(1).values], 1
        ),
        "window_blocks": F.adaptive_avg_pool2d(window[:, None], BLOCKS)[:, 0],
        "video_stats": video_stats,
        "video_samples": video_samples,
    }
    metadata = {
        "row": row["row"],
        "input_key": key,
        "input_sha256": json.dumps(windows[key][1]),
        "input_hw": json.dumps(list(x.shape[2:])),
        "clip": json.dumps({"stem": clip["stem"], "sha256": clip["sha256"]}),
        "frame_sha256": json.dumps(frame_sha256),
        "frame_hw": json.dumps([clip["height"], clip["width"]]),
        "encoder": json.dumps(encoder),
        "metric": json.dumps(metric),
        "window": str(WINDOW),
        "blocks": str(BLOCKS),
        "grid": str(GRID),
        "f64_agree": f"{f64_agree:.3e}",
        **versions,
    }
    path = pathlib.Path(row["fixture"])
    save(path, tensors, metadata)
    print(
        f"{row['row']} {path.name}: window {tuple(window.shape)} peak {window_peak:.4f},"
        f" f64 agrees {f64_agree:.2e}; video {tuple(video.shape)} mean"
        f" {float(video.mean()):.4f}, {float(video.min()):.4f} to {float(video.max()):.4f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("plan", help="the plan `depth-fixture-plan` writes")
    parser.add_argument(
        "--upstream",
        type=pathlib.Path,
        required=True,
        help="a Video-Depth-Anything checkout at 4f5ae23",
    )
    parser.add_argument(
        "--checks",
        nargs="+",
        choices=CHECKS,
        default=list(CHECKS),
        help="the checks to make the fixtures of (default: both)",
    )
    args = parser.parse_args()
    main(args.plan, args.upstream, args.checks)
