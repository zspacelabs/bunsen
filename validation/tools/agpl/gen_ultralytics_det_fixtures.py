# SPDX-License-Identifier: AGPL-3.0-only
"""Generate the YOLO detector validation fixtures: the reference's answers on the test photos.

This script imports the `ultralytics` package (AGPL-3.0), so it is AGPL-3.0 itself, and sits in
`validation/tools/agpl/` beside that licence. Nothing in bunsen's crates imports or derives from
it. It writes the fixtures `detection-model-validation` checks the `yolo` kit's detector rows
against.

Reads the plan `detection-fixture-plan` writes (`detection-model-validation`'s docs): each row's
release file, in bunsen's cache, and the committed CC0 photos of `crates/dev/bunsen-test-images`.

Per photo, the package's own predictor at its defaults reads the file (`imread`, BGR) and builds
its input: the letterbox to 640 that pads each side to a multiple of 32, RGB, divided by 255.
Every row's predictor must build the same input, and the plan's transform must be the one bunsen
states for it (a 640 letterbox, unaliased bilinear, pad 114 / 255 to a multiple of 32, mean 0,
std 1); a row whose transform is another is refused. The inputs, `input_<photo>` `[1, 3, h, w]`
float32, are written to the plan's `inputs` path, in the cache: local, never committed, as they
are pixels.

For each row, the release file's own pickled model, loaded by the package (its classes on the
path), runs in float64 on the CPU on each input. Its eval output is the decoded predictions
(`[1, 4 + classes, points]`, boxes as centre and size, class scores after the sigmoid) and the
raw parts (`boxes` `[1, 4 * bins, points]`, `scores` `[1, classes, points]`). The predictor's
own suppression (`non_max_suppression` at the predictor's arguments) and its `scale_boxes`
select the detections from the float64 predictions. The row's fixture (committed) holds, per
photo, as float32:

- `raw_mean_<photo>`, `raw_mean_abs_<photo>`: each raw channel's mean and mean absolute value over
  every point, the box channels then the class channels (`[4 * bins + classes]`);
- `top_index_<photo>` (int64) and `top_decoded_<photo>`: the `TOP_K` points of the highest best
  class score, best first, and their decoded rows, boxes as corners `x1, y1, x2, y2` in input
  pixels then the class scores (`[TOP_K, 4 + classes]`);
- `detections_<photo>`: the selected detections, `[n, 6]`: corners in source pixels, score,
  class.

A detector with a second tower copy (YOLO26's) is held in bunsen's default mode for it, top-k on
the second copy: its raw means, best points and decode are the second copy's (decoded by the
package, the head's first towers swapped for the second's for one forward), and its detections
the head's own top-k (`max_det` pairs) above the confidence threshold. `suppression_<photo>`
holds the first copy's suppressed detections beside them, the predictor's own default.

Its safetensors metadata holds the row, the modes (the fixture's first), the input key and each input's SHA-256 (of its float32
bytes) and size, the photos' files and sizes, the predictor's arguments, `TOP_K`, the versions
below, and the release file's own facts: the version that saved it, its class names, its head's
bins, classes and strides, its batch norms' epsilons, and its activations' kinds.

Run from the repository root:

    cargo run -q --manifest-path validation/Cargo.toml -p detection-model-validation \\
        --features checkpoints --bin detection-fixture-plan \\
        > /media/Data/bunsen-tmp/ultralytics/plan-det.json
    /media/Data/bunsen-tmp/ultralytics/venv/bin/python -I \\
        validation/tools/agpl/gen_ultralytics_det_fixtures.py \\
        /media/Data/bunsen-tmp/ultralytics/plan-det.json

Pinned versions used to produce the committed fixtures: ultralytics 8.4.228, torch 2.15.0,
OpenCV 5.1.0, safetensors 0.8.0. The package's analytics are off (`yolo settings
sync=False`).
"""

import hashlib
import json
import pathlib
import sys

import cv2
import torch
import ultralytics
from safetensors.torch import save_file
from ultralytics import YOLO
from ultralytics.utils import nms, ops
from ultralytics.utils.patches import imread

# How many points of each photo's decoded predictions a fixture keeps: the best.
TOP_K = 32

# The transform bunsen's rows state for the package's detection predictor.
STATED = {
    "channels": 3,
    "size": [640, 640],
    "interpolation": "BilinearUnaliased",
    "crop_pct": 1.0,
    "crop_mode": "Letterbox",
    "mean": [0.0, 0.0, 0.0],
    "std": [1.0, 1.0, 1.0],
    "pad_multiple": 32,
}
PAD_FILL = 114 / 255


def check_transform(t: dict) -> None:
    """Refuses a plan transform other than the one bunsen states for the predictor's."""
    stated = {k: t.get(k) for k in STATED}
    fill = t.get("pad_fill") or []
    if stated != STATED or len(fill) != 3 or any(abs(v - PAD_FILL) > 1e-7 for v in fill):
        raise SystemExit(f"not the package's detection transform: {t}")


def facts(net: torch.nn.Module) -> dict:
    """The release file's facts its tensors don't carry: its class names, its head's bins,
    classes and strides, its batch norms' epsilons and its activations' kinds (each as the
    sorted set of what the model holds)."""
    head = net.model[-1]
    eps = sorted({m.eps for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)})
    acts = sorted(
        {
            type(m.act).__name__
            for m in net.modules()
            if isinstance(getattr(m, "act", None), torch.nn.Module)
        }
    )
    names = net.names
    return {
        "names": json.dumps([names[i] for i in range(len(names))]),
        "bins": str(head.reg_max),
        "classes": str(head.nc),
        "strides": json.dumps([int(s) for s in head.stride.tolist()]),
        "norm_eps": json.dumps(eps),
        "acts": json.dumps(acts),
    }


def second_copy_decoded(net: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """The head's decoded predictions from its second tower copy: its first copy's towers
    swapped for the second's for one forward (the package's own decode, of the other towers)."""
    head = net.model[-1]
    first = head.cv2, head.cv3
    head.cv2, head.cv3 = head.one2one_cv2, head.one2one_cv3
    try:
        with torch.no_grad():
            y, _ = net(x)
    finally:
        head.cv2, head.cv3 = first
    return y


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
        args = {k: getattr(predictor.args, k) for k in ("imgsz", "conf", "iou", "max_det")}
        args["agnostic_nms"] = bool(predictor.args.agnostic_nms)
        args["rect"] = bool(getattr(predictor.args, "rect", True))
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
        head = net.model[-1]
        # A detector with a second tower copy (YOLO26's): its fixture follows bunsen's default
        # mode, top-k on the second copy; its suppression on the first is checked beside it.
        two_copies = hasattr(head, "one2one_cv2")
        if two_copies:
            head.end2end = False
        tensors: dict = {}
        found = {}
        for stem, x in batch.items():
            x64 = x.to(torch.float64)
            with torch.no_grad():
                y, raw = net(x64)
            if two_copies:
                o2o = raw["one2one"]
                parts = torch.cat([o2o["boxes"][0], o2o["scores"][0]], 0)
                mode_y = second_copy_decoded(net, x64)
            else:
                parts = torch.cat([raw["boxes"][0], raw["scores"][0]], 0)
                mode_y = y
            tensors[f"raw_mean_{stem}"] = parts.mean(1)
            tensors[f"raw_mean_abs_{stem}"] = parts.abs().mean(1)

            pred = mode_y[0]
            best = pred[4:].max(0).values
            top = torch.argsort(best, descending=True, stable=True)[:TOP_K]
            cxcy, wh = pred[:2, top], pred[2:4, top]
            xyxy = torch.cat([cxcy - wh / 2, cxcy + wh / 2], 0)
            tensors[f"top_index_{stem}"] = top.to(torch.int64)
            tensors[f"top_decoded_{stem}"] = torch.cat([xyxy, pred[4:, top]], 0).T

            [kept] = nms.non_max_suppression(
                y.clone(),
                args["conf"],
                args["iou"],
                None,
                args["agnostic_nms"],
                max_det=args["max_det"],
                nc=0,
                end2end=False,
            )
            kept[:, :4] = ops.scale_boxes(x.shape[2:], kept[:, :4], sources[stem].shape)
            if two_copies:
                tensors[f"suppression_{stem}"] = kept[:, :6]
                # The head's own top-k of the second copy, then the predictor's threshold.
                head.end2end, head.max_det = True, args["max_det"]
                with torch.no_grad():
                    out = net(x64)
                head.end2end = False
                rows = (out[0] if isinstance(out, (tuple, list)) else out)[0]
                top_k = rows[rows[:, 4] > args["conf"]].clone()
                top_k[:, :4] = ops.scale_boxes(x.shape[2:], top_k[:, :4], sources[stem].shape)
                selected = top_k
            else:
                selected = kept
            tensors[f"detections_{stem}"] = selected[:, :6]
            found[stem] = [
                (int(c), round(float(s), 3)) for c, s in zip(selected[:, 5], selected[:, 4])
            ]

            # The predictor's own float32 run, as a cross-check of the selection path.
            [result] = model.predict(sources[stem], verbose=False)
            assert len(result.boxes) == len(kept), (row["row"], stem, len(result.boxes))

        tensors = {
            k: (v if v.dtype == torch.int64 else v.to(torch.float32)).contiguous()
            for k, v in tensors.items()
        }
        batch_shas = inputs[key][1]
        metadata = {
            "row": row["row"],
            "input_key": key,
            "input_sha256": json.dumps(batch_shas, sort_keys=True),
            "input_hw": json.dumps({s: list(t.shape[2:]) for s, t in batch.items()}),
            "photos": json.dumps(
                [
                    {"stem": p["stem"], "sha256": p["sha256"],
                     "source_hw": list(sources[p["stem"]].shape[:2])}
                    for p in photos
                ]
            ),
            "predictor": json.dumps(args),
            "top_k": str(TOP_K),
            "modes": json.dumps(["top-k", "suppression"] if two_copies else ["suppression"]),
            "saved_by": str(checkpoint.get("version")),
            **facts(net),
            **versions,
        }
        path = pathlib.Path(row["fixture"])
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(path), metadata=metadata)
        print(row["row"], path.name, "eps", metadata["norm_eps"], "acts", metadata["acts"])
        for stem, dets in found.items():
            print("  ", stem, dets)


if __name__ == "__main__":
    main(sys.argv[1])
