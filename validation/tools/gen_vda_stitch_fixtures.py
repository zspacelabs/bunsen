"""Generate Video-Depth-Anything's stitching fixture: upstream's windowed video inference on
seeded per-window depth maps, with no model.

`kits::images::depth::driver::video` is checked against upstream Video-Depth-Anything's
`VideoDepthAnything.infer_video_depth` (`video_depth_anything/video_depth.py`): its windows of
32 frames stepping 22, the last frame repeated to fill the last window, the keyframes of each
window's inputs re-fed as the next window's first 10, each window's depth resized to the
source, the least-squares scale and shift on two keyframes (`compute_scale_and_shift`, none
for a metric model), the 8-frame blend over the overlap (`get_interpolate_frames`) and the
clamp at 0.

The function runs as upstream wrote it, called on a stand-in for the model:

- `self` is a stand-in with upstream's `metric` flag and a `forward` that reads which source
  frame each of its window's inputs is, and returns seeded depth maps for them: for window
  `w`, `relu(a_w * base[frame] + b_w + 0.3 * noise)`, a per-frame base in `[0, 1)` under a
  per-window affine (as a relative model's windows disagree in scale and shift) and noise, at
  the source's size (so upstream's resize to the source is the identity). The first window's
  offset is -0.3 and the others' in `[0.5, 1)`, so the alignment shifts the later windows
  down and the clamp at 0 is exercised.
- The transform pipeline (`Compose`, as `video_depth.py` names it) is a stand-in that gives
  each frame's index as a `[1, 1, 1]` image: frame `k` is a frame of the value `k`.

Two runs per case. The float64 run (`depth`) is the stitching in float64, as bunsen's float64
check runs it: its inputs and maps float64, and `utils.util`'s `np` a view of numpy whose
`float32` is `float64`, so `compute_scale_and_shift` sums in float64 (upstream casts to float32
first). The float32 run (`depth_f32`) is upstream's own precision: its maps the float32
rounding of the same windows, `compute_scale_and_shift` as upstream has it.

Cases, at 3x4 frames:

| case | frames | depth | windows | what it covers |
|---|---|---|---|---|
| `clip50` | 50 | relative | 3 | not a multiple of the step: two blends, a padded last window |
| `clip50_metric` | 50 | metric | 3 | the same, no alignment (`metric=True`) |
| `clip44` | 44 | relative | 2 | a multiple of the step |
| `clip25` | 25 | relative | 2 | shorter than a window, longer than a step |
| `clip20` | 20 | relative | 1 | shorter than a step: one padded window |
| `clip20_metric` | 20 | metric | 1 | the same, metric |

Under `crates/public/bunsen/testdata/depth_anything/video_depth_anything_stitch.safetensors`,
for each case `{case}`:

- `io.{case}.windows`, `[windows, 32, 3, 4]` float64: each window's maps, as the stand-in
  returned them;
- `io.{case}.window_frames`, `[windows, 32]` float64: the source frame of each window's
  inputs, as the stand-in read them;
- `io.{case}.depth`, `[frames, 3, 4]` float64: the float64 run's depth;
- `io.{case}.depth_f32`, `[frames, 3, 4]` float32: the float32 run's.

Run from the repository root, with a checkout of the upstream repository at 4f5ae23:

    /media/Data/bunsen-tmp/stackD/sd-depth-card/venv/bin/python -I \
        validation/tools/gen_vda_stitch_fixtures.py --upstream UPSTREAM

`video_depth.py` imports its model's modules, OpenCV, torchvision, tqdm and (through
`dpt_temporal.py`) easydict; none of them runs but tqdm, which is replaced by a plain
iteration.

Pinned versions used to produce the committed fixture: Video-Depth-Anything 4f5ae23, torch
2.15.0+cpu, numpy 2.5.4, safetensors 0.8.0.
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from toy_fixture import TESTDATA, shapes, write  # noqa: E402

OUT = TESTDATA / "depth_anything" / "video_depth_anything_stitch.safetensors"

# Each case: its frame count, whether the model is metric, and its seed.
CASES = {
    "clip50": dict(frames=50, metric=False, seed=1301),
    "clip50_metric": dict(frames=50, metric=True, seed=1302),
    "clip44": dict(frames=44, metric=False, seed=1303),
    "clip25": dict(frames=25, metric=False, seed=1304),
    "clip20": dict(frames=20, metric=False, seed=1305),
    "clip20_metric": dict(frames=20, metric=True, seed=1306),
}

# The frames' `[height, width]`: a ratio under upstream's 16:9 limit.
SIZE = (3, 4)


class Float64Numpy:
    """numpy, but `float32` is `float64`: `compute_scale_and_shift`'s casts become float64."""

    def __getattr__(self, name):
        return np.float64 if name == "float32" else getattr(np, name)


class FrameIndexTransform:
    """The stand-in for upstream's transform pipeline: a frame's index, as a `[1, 1, 1]`
    image of `dtype` (upstream hands it `frame.astype(np.float32) / 255.0`)."""

    def __init__(self, dtype):
        self.dtype = dtype

    def __call__(self, sample):
        index = np.round(sample["image"][0, 0, 0] * 255.0)
        return {"image": np.full((1, 1, 1), index, dtype=self.dtype)}


class StandInModel:
    """The stand-in for `self`: upstream's `metric` flag, and a `forward` of seeded depth
    maps for the source frames its window holds."""

    def __init__(self, metric, base, windows, dtype):
        self.metric = metric
        self.base = base
        self.windows = windows
        self.dtype = dtype
        self.window_frames = []

    def forward(self, x):
        # x: [1, 32, 1, 1, 1], each input its source frame's index.
        frames = [int(v) for v in x[0, :, 0, 0, 0].tolist()]
        w = len(self.window_frames)
        self.window_frames.append(frames)
        return torch.from_numpy(self.windows[w]).to(self.dtype).unsqueeze(0)


def window_maps(base, frames, a, b, noise):
    """A window's maps: `relu(a * base[frame] + b + 0.3 * noise)`."""
    return np.maximum(a * base[frames] + b + 0.3 * noise, 0.0)


def run(vd, util, case, base, windows, dtype):
    """Upstream's `infer_video_depth` on the case's frames, the stand-in's windows in
    `dtype`; returns the depth and the window frames the stand-in read."""
    frames = np.stack(
        [np.full((*SIZE, 3), k, dtype=np.float64) for k in range(case["frames"])]
    )
    model = StandInModel(case["metric"], base, windows, dtype)
    vd.Compose = lambda steps: FrameIndexTransform(
        np.float64 if dtype == torch.float64 else np.float32
    )
    saved = util.np
    if dtype == torch.float64:
        util.np = Float64Numpy()
    try:
        depth, _ = vd.VideoDepthAnything.infer_video_depth(
            model, frames, target_fps=30, device="cpu", fp32=True
        )
    finally:
        util.np = saved
    return depth, model.window_frames


def make_case(vd, util, name, case):
    rng = np.random.default_rng(case["seed"])
    count = case["frames"]
    base = rng.uniform(0.0, 1.0, (count, *SIZE))

    # Upstream's windows: 32 frames from each multiple of 22 below the count, the inputs
    # holding the frames upstream's re-feed and fill put there (checked against the
    # stand-in's reading below).
    starts = list(range(0, count, 22))
    expected_frames = []
    for w, start in enumerate(starts):
        if w == 0:
            frames = list(range(start, start + 32))
        else:
            prev = expected_frames[-1]
            keyframes = [0, 12, 24, 25, 26, 27, 28, 29, 30, 31]
            frames = [prev[k] for k in keyframes] + list(range(start + 10, start + 32))
        expected_frames.append([min(f, count - 1) for f in frames])
    windows = np.stack(
        [
            window_maps(
                base,
                frames,
                rng.uniform(0.5, 2.0),
                -0.3 if w == 0 else rng.uniform(0.5, 1.0),
                rng.standard_normal((32, *SIZE)),
            )
            for w, frames in enumerate(expected_frames)
        ]
    )

    depth, read = run(vd, util, case, base, windows, torch.float64)
    assert read == expected_frames, f"{name}: upstream's windows are not the expected ones"
    depth_f32, read_f32 = run(vd, util, case, base, windows, torch.float32)
    assert read_f32 == read
    assert depth.dtype == np.float64 and depth_f32.dtype == np.float32
    assert depth.shape == (count, *SIZE)

    # The first window's frames before its blend are its maps as they came: upstream's
    # resize to the source is the identity here.
    first = min(24, count)
    assert np.array_equal(depth[:first], windows[0][:first])
    if not case["metric"] and count > 32:
        # Zeros among the frames only later windows give come from the clamp: their shifted
        # maps went below 0.
        assert (depth[32:] == 0).sum() > 0, f"{name}: no clamp exercised"
    gap = np.abs(depth - depth_f32.astype(np.float64)).max()
    print(f"{name}: {len(windows)} windows; float32 run within {gap:.3e} of float64")
    return {
        f"io.{name}.windows": torch.from_numpy(windows),
        f"io.{name}.window_frames": torch.tensor(read, dtype=torch.float64),
        f"io.{name}.depth": torch.from_numpy(depth),
        f"io.{name}.depth_f32": torch.from_numpy(depth_f32),
    }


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
    import utils.util as util
    import video_depth_anything.video_depth as vd

    vd.tqdm = lambda it: it
    io = {}
    for name, case in CASES.items():
        io.update(make_case(vd, util, name, case))
    write(OUT, io)
    print(shapes(io))


if __name__ == "__main__":
    main()
