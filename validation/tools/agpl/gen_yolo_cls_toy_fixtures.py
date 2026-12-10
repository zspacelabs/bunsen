# SPDX-License-Identifier: AGPL-3.0-only
"""Generate the yolo-cls kit's toy fixtures: tiny seeded reference classifiers and their answers.

This script imports the `ultralytics` package (AGPL-3.0), so it is AGPL-3.0 itself, and sits in
`validation/tools/agpl/` beside that licence. It builds models with the package's own classes and
seeded random weights; no trained weights are involved, and nothing in bunsen's crates imports or
derives from this file.

Each toy is a classification model built from a layer table and a scale, as the package builds
its released classifiers, with 10 classes:

- `toy_v8_cls`: the YOLOv8 classification table at depth 0.33, width 0.125: a stem conv, then four
  stages of a strided conv and a cross-stage block (8, 16, 32, 64, 128 wide; 1, 2, 2, 1 units), on
  32x32 images;
- `toy_v8_cls_deep`: the same at depth 0.67 (2, 4, 4, 2 units), on 40x40 images, so the stages
  see odd sizes (20, 10, 5, 3, 2).
- `toy_11_cls`: the YOLO11 classification table at depth 0.5, width 0.125: the same stem and
  strided convs, each stage's cross-stage block of narrow residual pairs (the first two stages) or
  nested aggregations (the last two), and the attention aggregation after the last stage's block
  (8 to 128 wide; one unit each; one head of 64), on 64x64 images (the attention sees 2x2);
- `toy_11_cls_deep`: the same table at depth 1.0 (two units each), its scale named `l`, so the
  package's rule for sizes m, l and x makes every block's units nested aggregations, with a channel
  cap of 512, on 72x72 images (36, 18, 9, 5, 3: the attention sees 3x3).

Each is built with seeded weights, the batch norms' gains, shifts and running statistics random,
so a misplaced norm shows, and rounded to float16, as the release files store theirs; it runs in
float64 on those rounded weights. A two-image batch runs through it; the outputs
kept are the stem's and each stage's (the layer outputs at the layer table's indices 0, 2, 4, 6
and 8 for YOLOv8; 0, 2, 4, 6 and 9, the attention aggregation, for YOLO11), the pooled features
the classifier's linear layer reads, and the logits it returns.

Two files per toy, in `crates/public/bunsen/testdata/yolo/`:

- `{toy}.pt`: the model as the released checkpoints store theirs: a pickle whose `model` is the
  pickled module in float16, with an `epoch` beside it. The kit reads it as it reads a
  release file.
- `{toy}.safetensors`: the answers, as `io.*`: `images`, `stage_0` to `stage_4`, `pooled`,
  `logits`.

Run from the repository root:

    /media/Data/bunsen-tmp/ultralytics/venv/bin/python -I \\
        validation/tools/agpl/gen_yolo_cls_toy_fixtures.py

Pinned versions used to produce the committed fixtures: ultralytics 8.4.228, torch 2.15.0.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from ultralytics.nn.tasks import ClassificationModel  # noqa: E402

from toy_fixture import (  # noqa: E402
    TESTDATA,
    build,
    init_running_stats,
    init_weights,
    io_tensors,
    write,
)

OUT = TESTDATA / "yolo"

# The YOLOv8 classification layer table: a stem conv, then four stages of a strided conv and a
# cross-stage block (its residual units' shortcut on), then the classifier.
V8_CLS = [
    [-1, 1, "Conv", [64, 3, 2]],
    [-1, 1, "Conv", [128, 3, 2]],
    [-1, 3, "C2f", [128, True]],
    [-1, 1, "Conv", [256, 3, 2]],
    [-1, 6, "C2f", [256, True]],
    [-1, 1, "Conv", [512, 3, 2]],
    [-1, 6, "C2f", [512, True]],
    [-1, 1, "Conv", [1024, 3, 2]],
    [-1, 3, "C2f", [1024, True]],
]

# The YOLO11 classification layer table (YOLO26's is the same): the same stem and strided convs;
# each stage's cross-stage block (its output width, whether its units are nested aggregations, its
# hidden width's share of the output), and after the last one the attention aggregation.
V11_CLS = [
    [-1, 1, "Conv", [64, 3, 2]],
    [-1, 1, "Conv", [128, 3, 2]],
    [-1, 2, "C3k2", [256, False, 0.25]],
    [-1, 1, "Conv", [256, 3, 2]],
    [-1, 2, "C3k2", [512, False, 0.25]],
    [-1, 1, "Conv", [512, 3, 2]],
    [-1, 2, "C3k2", [512, True]],
    [-1, 1, "Conv", [1024, 3, 2]],
    [-1, 2, "C3k2", [1024, True]],
    [-1, 2, "C2PSA", [1024]],
]

# The layer indices whose outputs are the stem's and the stages'.
V8_STAGES = [0, 2, 4, 6, 8]
V11_STAGES = [0, 2, 4, 6, 9]

# Each toy's seed is its position here: a new toy goes at the end. `size` names the scale: the
# package makes every cross-stage block's units nested aggregations at m, l and x.
TOYS = {
    "toy_v8_cls": dict(table=V8_CLS, stages=V8_STAGES, scale=[0.33, 0.125, 1024], side=32),
    "toy_v8_cls_deep": dict(table=V8_CLS, stages=V8_STAGES, scale=[0.67, 0.125, 1024], side=40),
    "toy_11_cls": dict(table=V11_CLS, stages=V11_STAGES, scale=[0.5, 0.125, 1024], side=64),
    "toy_11_cls_deep": dict(
        table=V11_CLS, stages=V11_STAGES, scale=[1.0, 0.125, 512], side=72, size="l"
    ),
}


def config(table: list, scale: list, size: str) -> dict:
    """The model's configuration: the layer table, one scale named `size`, 10 classes."""
    return {
        "nc": 10,
        "scales": {size: scale},
        "scale": size,
        "backbone": table,
        "head": [[-1, 1, "Classify", ["nc"]]],
    }


def norm_names(model: torch.nn.Module) -> set:
    """The parameter names of the model's batch norms."""
    names = set()
    for prefix, module in model.named_modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            names.update(f"{prefix}.{name}" for name, _ in module.named_parameters())
    return names


def main() -> None:
    for i, (name, toy) in enumerate(TOYS.items()):
        cfg = config(toy["table"], toy["scale"], toy.get("size", "toy"))
        stage_layers = toy["stages"]
        model = build(lambda: ClassificationModel(cfg, ch=3, nc=10, verbose=False), seed=4321 + i)
        norms = norm_names(model)
        init_weights(model, norm_bias=0.1, is_norm=lambda n: n in norms and n.endswith(".weight"))
        init_running_stats(model)
        # The release files store float16: the reference runs on the weights rounded to it.
        model = model.half().double()

        torch.manual_seed(77 + i)
        side = toy["side"]
        images = torch.rand(2, 3, side, side, dtype=torch.float64)

        layers = model.model
        stages = {}
        hooks = [
            layers[index].register_forward_hook(
                lambda _m, _i, out, k=k: stages.__setitem__(f"stage_{k}", out)
            )
            for k, index in enumerate(stage_layers)
        ]
        linear = layers[-1].linear
        seen = {}
        hooks.append(
            linear.register_forward_pre_hook(lambda _m, args: seen.__setitem__("pooled", args[0]))
        )
        hooks.append(linear.register_forward_hook(lambda _m, _i, out: seen.__setitem__("logits", out)))
        with torch.no_grad():
            model(images)
        # The hooks hold closures, which the checkpoint's pickle cannot.
        for hook in hooks:
            hook.remove()
        assert len(stages) == len(stage_layers), sorted(stages)

        io = {"images": images, **stages, **seen}
        write(OUT / f"{name}.safetensors", io_tensors(io))
        OUT.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.half(), "epoch": -1}, OUT / f"{name}.pt")
        print(name, {k: tuple(v.shape) for k, v in io.items()})


if __name__ == "__main__":
    main()
