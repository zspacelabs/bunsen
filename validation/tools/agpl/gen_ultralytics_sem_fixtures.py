# SPDX-License-Identifier: AGPL-3.0-only
"""Generate the YOLO semantic segmenter validation fixtures: the reference's answers on the photos.

This script imports the `ultralytics` package (AGPL-3.0), so it is AGPL-3.0 itself, and sits in
`validation/tools/agpl/` beside that licence. Nothing in bunsen's crates imports or derives from
it. It writes the fixtures `segmentation-model-validation` checks the `yolo-sem` kit's rows
against.

Reads the plan `segmentation-fixture-plan` writes (`segmentation-model-validation`'s docs): each
row's release file, in bunsen's cache, and the committed CC0 photos of
`crates/dev/bunsen-test-images`.

Per photo, the package's own predictor at its defaults reads the file (`imread`, BGR) and builds
its input: the letterbox to 1024 that pads each side to a multiple of 32, RGB, divided by 255.
Every row's predictor must build the same input, and the plan's transform must be the one bunsen
states for it (a 1024 letterbox, unaliased bilinear, pad 114 / 255 to a multiple of 32, mean 0,
std 1); a row whose transform is another is refused. The inputs, `input_<photo>` `[1, 3, h, w]`
float32, are written to the plan's `inputs` path, in the cache: local, never committed, as they
are pixels.

For each row, the release file's own pickled model, loaded by the package (its classes on the
path), runs in float64 on the CPU on each input. Its eval output is the class logits,
`[1, classes, h / 8, w / 8]`. The class map is the predictor's, in float64: the logits resized to
the input (bilinear, half-pixel centres), cut to the letterbox's content span, resized to the
photo's size, arg-maxed. The row's fixture (committed) holds, per photo:

- `logit_mean_<photo>`, `logit_mean_abs_<photo>` (float32): each class's logit mean and mean
  absolute value over the logit map;
- the class map, run-length encoded row-major: `class_runs_<photo>` (uint8, each run's class) and
  `run_lengths_<photo>` (int32, its length);
- `near_ties_<photo>` (int64): the pixels (row-major indices) whose best logit leads its runner-up
  by less than `TIE`, where either class is within a lower precision's error.

The predictor's own float32 class map is checked against the float64 one: they agree off the near
ties.

Its safetensors metadata holds the row, the input key and each input's SHA-256 (of its float32
bytes) and size, each logit map's size, the photos' files and sizes, the predictor's arguments,
`TIE`, the versions below, and the release file's own facts: the version that saved it, its class
names, its batch norms' epsilons, and its activations' kinds.

Run from the repository root:

    cargo run -q --manifest-path validation/Cargo.toml -p segmentation-model-validation \\
        --features checkpoints --bin segmentation-fixture-plan \\
        > /media/Data/bunsen-tmp/ultralytics/plan-sem.json
    /media/Data/bunsen-tmp/ultralytics/venv/bin/python -I \\
        validation/tools/agpl/gen_ultralytics_sem_fixtures.py \\
        /media/Data/bunsen-tmp/ultralytics/plan-sem.json

Pinned versions used to produce the committed fixtures: ultralytics 8.4.228, torch 2.15.0,
OpenCV 5.1.0, safetensors 0.8.0. The package's analytics are off (`yolo settings
sync=False`).
"""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from ultralytics.utils import ops  # noqa: E402

from ultralytics_plan import (  # noqa: E402
    PhotoPlan,
    check_transform,
    class_names,
    load_net,
    norm_facts,
)

# A pixel whose best logit leads its runner-up by less than this is a near tie.
TIE = 1e-2

# The transform bunsen's rows state for the package's semantic predictor.
STATED = {
    "channels": 3,
    "size": [1024, 1024],
    "interpolation": "BilinearUnaliased",
    "crop_pct": 1.0,
    "crop_mode": "Letterbox",
    "mean": [0.0, 0.0, 0.0],
    "std": [1.0, 1.0, 1.0],
    "pad_multiple": 32,
}
PAD_FILL = 114 / 255


def facts(net: torch.nn.Module) -> dict:
    """The release file's facts its tensors don't carry: its class names and count, and its
    norms' and activations' (`norm_facts`)."""
    return {
        "names": class_names(net),
        "classes": str(net.model[-1].nc),
        **norm_facts(net),
    }


def class_map(logits: torch.Tensor, in_shape, source_shape) -> tuple:
    """The predictor's class map of `logits` (`[1, classes, h, w]`), in their dtype: resized to
    the input, cut to the letterbox's content span, resized to the source, arg-maxed. Returns
    the map (`[H, W]`, int64) and each pixel's lead over its runner-up."""
    resized = F.interpolate(logits, in_shape, mode="bilinear", align_corners=False)
    top, left, h, w = ops.letterbox_span(in_shape, source_shape)
    content = resized[..., top : top + h, left : left + w]
    if (h, w) != tuple(source_shape):
        content = F.interpolate(content, source_shape, mode="bilinear", align_corners=False)
    best = content[0].topk(2, dim=0)
    return best.indices[0], best.values[0] - best.values[1]


def runs(flat: np.ndarray) -> tuple:
    """`flat`'s run-length encoding: each run's value and length."""
    edges = np.flatnonzero(np.diff(flat)) + 1
    starts = np.concatenate([[0], edges])
    lengths = np.diff(np.concatenate([starts, [len(flat)]]))
    return flat[starts], lengths


def main(plan_path: str) -> None:
    plan = PhotoPlan(plan_path)
    sources = plan.sources
    for row in plan.rows:
        check_transform(row["transform"], STATED, "semantic", pad_fill=PAD_FILL)
        model, predictor, batch = plan.reference_inputs(row)
        args = {"imgsz": predictor.args.imgsz, "rect": bool(getattr(predictor.args, "rect", True))}

        checkpoint, net = load_net(row)
        tensors: dict = {}
        logits_hw: dict = {}
        found = {}
        for stem, x in batch.items():
            with torch.no_grad():
                logits = net(x.to(torch.float64))
            logits = logits[0] if isinstance(logits, (tuple, list)) else logits
            logits_hw[stem] = list(logits.shape[2:])
            tensors[f"logit_mean_{stem}"] = logits[0].mean((1, 2))
            tensors[f"logit_mean_abs_{stem}"] = logits[0].abs().mean((1, 2))
            in_shape = tuple(x.shape[2:])
            source_shape = sources[stem].shape[:2]
            classes, lead = class_map(logits, in_shape, source_shape)
            flat = classes.reshape(-1).numpy().astype(np.uint8)
            values, lengths = runs(flat)
            tensors[f"class_runs_{stem}"] = torch.from_numpy(values.astype(np.uint8))
            tensors[f"run_lengths_{stem}"] = torch.from_numpy(lengths.astype(np.int32))
            ties = torch.from_numpy(np.flatnonzero(lead.reshape(-1).numpy() < TIE))
            tensors[f"near_ties_{stem}"] = ties.to(torch.int64)

            # The predictor's own float32 class map agrees off the near ties.
            [result] = model.predict(sources[stem], verbose=False)
            theirs = torch.as_tensor(np.asarray(result.semantic_mask.data)).reshape(-1)
            ours = classes.reshape(-1)
            off_ties = torch.ones_like(ours, dtype=torch.bool)
            off_ties[ties] = False
            disagree = int((theirs.to(torch.int64) != ours)[off_ties].sum())
            assert disagree == 0, (row["row"], stem, disagree)
            counts = torch.bincount(ours, minlength=len(net.names))
            found[stem] = (len(values), len(ties), counts.argsort(descending=True)[:3].tolist())

        metadata = {
            **plan.metadata(row, batch, checkpoint, args),
            "logits_hw": json.dumps(logits_hw),
            "tie": str(TIE),
            **facts(net),
        }
        path = plan.save_fixture(row, tensors, metadata)
        print(row["row"], path.name, "eps", metadata["norm_eps"], "acts", metadata["acts"])
        for stem, (n_runs, n_ties, top) in found.items():
            print("  ", stem, "runs", n_runs, "near ties", n_ties, "largest classes", top)


if __name__ == "__main__":
    main(sys.argv[1])
