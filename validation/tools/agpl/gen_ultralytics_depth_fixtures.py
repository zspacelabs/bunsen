# SPDX-License-Identifier: AGPL-3.0-only
"""Generate the YOLO depth estimator validation fixtures: the reference's answers on the photos.

This script imports the `ultralytics` package (AGPL-3.0), so it is AGPL-3.0 itself, and sits in
`validation/tools/agpl/` beside that licence. Nothing in bunsen's crates imports or derives from
it. It writes the fixtures `depth-model-validation` checks the `yolo-depth` kit's rows against.

Reads the plan `depth-fixture-plan` writes (`depth-model-validation`'s docs): each row's release
file, in bunsen's cache, and the committed CC0 photos of `crates/dev/bunsen-test-images`.

Per photo, the package's own predictor at its defaults reads the file (`imread`, BGR) and builds
its input: the photo stretched to 768x768 (each axis on its own), RGB, divided by 255. Every row's
predictor must build the same input, and the plan's transform must be the one bunsen states for
it (a 768 squash, unaliased bilinear, mean 0, std 1); a row whose transform is another is refused.
The inputs, `input_<photo>` `[1, 3, 768, 768]` float32, are written to the plan's `inputs` path, in
the cache: local, never committed, as they are pixels.

For each row, the release file's own pickled model, loaded by the package, runs in float64 on the
CPU on each input. Its eval output is the depth map in metres, `[1, 1, 192, 192]` (stride 4). The
source's depth map is the predictor's, in float64: the map resized to the input, then to the
photo's size, each bilinear with aligned corners. The row's fixture (committed) holds, per photo:

- `map_stats_<photo>` (float32 `[4]`): the model's map's mean, mean of its log, least and
  greatest value;
- `map_pooled_<photo>` (float32 `[24, 24]`): the model's map averaged over `8x8` blocks;
- `source_stats_<photo>` (float32 `[3]`): the source's depth map's mean, least and greatest value;
- `source_samples_<photo>` (float32 `[32, 32]`): the source's depth map at a `32x32` grid of
  pixels, row `(i * (H - 1) + 15) // 31` and column `(j * (W - 1) + 15) // 31` for `i, j` in
  `0..32` (the corners included).

The predictor's own float32 depth map is checked against the float64 one: within `AGREE`,
relatively.

Its safetensors metadata holds the row, the input key and each input's SHA-256 (of its float32
bytes) and size, each map's size, the photos' files and sizes, the predictor's arguments, the
versions below, and the release file's own facts: the version that saved it, its batch norms'
epsilons, its activations' kinds, and its head's calibration (`cal_a`, `cal_b`) and width.

Run from the repository root:

    cargo run -q --manifest-path validation/Cargo.toml -p depth-model-validation \\
        --features checkpoints --bin depth-fixture-plan \\
        > /media/Data/bunsen-tmp/ultralytics/plan-depth.json
    /media/Data/bunsen-tmp/ultralytics/venv/bin/python -I \\
        validation/tools/agpl/gen_ultralytics_depth_fixtures.py \\
        /media/Data/bunsen-tmp/ultralytics/plan-depth.json

Pinned versions used to produce the committed fixtures: ultralytics 8.4.228, torch 2.15.0,
OpenCV 5.1.0, safetensors 0.8.0. The package's analytics are off (`yolo settings
sync=False`).
"""

import hashlib
import json
import pathlib
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import ultralytics
from safetensors.torch import save_file
from ultralytics import YOLO
from ultralytics.utils.patches import imread

# The predictor's float32 depth map agrees with the float64 one within this, relatively.
AGREE = 1e-4

# The model's map is averaged over blocks of this side for the fixture.
POOL = 8

# The source's depth map is sampled on a grid of this side.
GRID = 32

# The transform bunsen's rows state for the package's depth predictor.
STATED = {
    "channels": 3,
    "size": [768, 768],
    "interpolation": "BilinearUnaliased",
    "crop_pct": 1.0,
    "crop_mode": "Squash",
    "mean": [0.0, 0.0, 0.0],
    "std": [1.0, 1.0, 1.0],
}


def check_transform(t: dict) -> None:
    """Refuses a plan transform other than the one bunsen states for the predictor's."""
    stated = {k: t.get(k) for k in STATED}
    if stated != STATED or t.get("pad_fill") or t.get("pad_multiple"):
        raise SystemExit(f"not the package's depth transform: {t}")


def facts(net: torch.nn.Module) -> dict:
    """The release file's facts its tensors don't carry: its batch norms' epsilons and its
    activations' kinds (each as the sorted set of what the model holds), and its head's width and
    calibration."""
    eps = sorted({m.eps for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)})
    acts = sorted(
        {
            type(m.act).__name__
            for m in net.modules()
            if isinstance(getattr(m, "act", None), torch.nn.Module)
        }
    )
    head = net.model[-1]
    return {
        "norm_eps": json.dumps(eps),
        "acts": json.dumps(acts),
        "head_width": str(head.proj[0].conv.out_channels),
        "calibration": json.dumps([float(head.cal_a), float(head.cal_b)]),
    }


def source_map(depth: torch.Tensor, in_shape, source_shape) -> torch.Tensor:
    """The predictor's depth map of `depth` (`[1, 1, h, w]`), in its dtype: resized to the input,
    then to the source, each bilinear with aligned corners. Returns `[H, W]`."""
    resized = F.interpolate(depth, in_shape, mode="bilinear", align_corners=True)
    return F.interpolate(resized, source_shape, mode="bilinear", align_corners=True)[0, 0]


def grid(side: int) -> list:
    """The `GRID` sample positions along a side of `side` pixels, corners included."""
    return [(i * (side - 1) + (GRID - 1) // 2) // (GRID - 1) for i in range(GRID)]


def sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def main(plan_path: str) -> None:
    plan = json.loads(pathlib.Path(plan_path).read_text())
    photos = plan["images"]
    for photo in photos:
        data = pathlib.Path(photo["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != photo["sha256"]:
            raise SystemExit(f"{photo['path']}: not the committed photo")
    sources = {p["stem"]: imread(p["path"]) for p in photos}
    versions = {
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "opencv": cv2.__version__,
    }

    inputs: dict = {}
    for row in plan["rows"]:
        check_transform(row["transform"])
        model = YOLO(row["checkpoint"])
        first = photos[0]["stem"]
        model.predict(sources[first], verbose=False)
        predictor = model.predictor
        args = {"imgsz": predictor.args.imgsz, "scale_fill": bool(predictor.scale_fill)}
        batch = {
            stem: predictor.preprocess([bgr]).to(torch.float32).cpu().contiguous()
            for stem, bgr in sources.items()
        }
        key = row["input_key"]
        if key in inputs:
            for stem, t in batch.items():
                assert torch.equal(t, inputs[key][0][stem]), (row["row"], stem)
        else:
            path = pathlib.Path(row["inputs"])
            path.parent.mkdir(parents=True, exist_ok=True)
            save_file(
                {f"input_{s}": t for s, t in batch.items()},
                str(path),
                metadata={"input_key": key, **versions},
            )
            inputs[key] = (batch, {s: sha256(t) for s, t in batch.items()})
            print("inputs", key, {s: tuple(t.shape) for s, t in batch.items()}, path)

        # The release file is a pickled module: it needs the full unpickler. The files are the
        # release's own, pinned by digest in the catalog and checked by bunsen's cache.
        checkpoint = torch.load(row["checkpoint"], map_location="cpu", weights_only=False)
        net = checkpoint["model"].to(torch.float64).eval()
        tensors: dict = {}
        map_hw: dict = {}
        found = {}
        for stem, x in batch.items():
            with torch.no_grad():
                depth = net(x.to(torch.float64))
            depth = depth[0] if isinstance(depth, (tuple, list)) else depth
            map_hw[stem] = list(depth.shape[2:])
            tensors[f"map_stats_{stem}"] = torch.stack(
                [depth.mean(), depth.log().mean(), depth.min(), depth.max()]
            )
            tensors[f"map_pooled_{stem}"] = F.avg_pool2d(depth, POOL)[0, 0]
            in_shape = tuple(x.shape[2:])
            source_shape = sources[stem].shape[:2]
            ours = source_map(depth, in_shape, source_shape)
            tensors[f"source_stats_{stem}"] = torch.stack([ours.mean(), ours.min(), ours.max()])
            rows, cols = grid(source_shape[0]), grid(source_shape[1])
            tensors[f"source_samples_{stem}"] = ours[rows][:, cols]

            # The predictor's own float32 depth map agrees with the float64 one.
            [result] = model.predict(sources[stem], verbose=False)
            theirs = torch.as_tensor(np.asarray(result.depth.data)).to(torch.float64)
            assert theirs.shape == ours.shape, (row["row"], stem, theirs.shape, ours.shape)
            agree = float(((theirs - ours).abs() / ours).max())
            assert agree < AGREE, (row["row"], stem, agree)
            found[stem] = (float(ours.mean()), float(ours.min()), float(ours.max()), agree)

        tensors = {k: v.to(torch.float32).contiguous() for k, v in tensors.items()}
        batch_shas = inputs[key][1]
        metadata = {
            "row": row["row"],
            "input_key": key,
            "input_sha256": json.dumps(batch_shas, sort_keys=True),
            "input_hw": json.dumps({s: list(t.shape[2:]) for s, t in batch.items()}),
            "map_hw": json.dumps(map_hw),
            "photos": json.dumps(
                [
                    {"stem": p["stem"], "sha256": p["sha256"],
                     "source_hw": list(sources[p["stem"]].shape[:2])}
                    for p in photos
                ]
            ),
            "predictor": json.dumps(args),
            "pool": str(POOL),
            "grid": str(GRID),
            "saved_by": str(checkpoint.get("version")),
            **facts(net),
            **versions,
        }
        path = pathlib.Path(row["fixture"])
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(path), metadata=metadata)
        print(row["row"], path.name, "eps", metadata["norm_eps"], "calibration",
              metadata["calibration"])
        for stem, (mean, low, high, agree) in found.items():
            print(f"   {stem} mean {mean:.4f} m, {low:.4f} to {high:.4f}; f32 agrees {agree:.2e}")


if __name__ == "__main__":
    main(sys.argv[1])
