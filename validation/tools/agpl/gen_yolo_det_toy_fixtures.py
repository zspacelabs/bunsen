# SPDX-License-Identifier: AGPL-3.0-only
"""Generate the YOLO detection line's toy fixtures: the reference package's blocks, seeded.

This script imports the `ultralytics` package (AGPL-3.0), so it is AGPL-3.0 itself, and sits in
`validation/tools/agpl/` beside that licence. It builds the package's own blocks with seeded random
weights; no trained weights are involved, and nothing in bunsen's crates imports or derives from
this file.

- `toy_v8_pooling_aggregation.safetensors`: the package's pooling aggregation in YOLOv8's form, on
  32 channels to 24: a 1x1 entry conv block to half the width, three chained 5x5 stride-1 max
  pools, the concat of the entry and every pool, a 1x1 conv block. The pinned package builds the
  entry unactivated; the YOLOv8 detection checkpoints carry it activated (SiLU), so the toy
  restores that (`scratch/yolo26/SPEC.md` `[ys_det_blocks]`). Every batch norm's epsilon is the
  checkpoints' 1e-3.

  It holds the block's weights under the package's names, `io.x` (a `[2, 32, 9, 11]` map: odd
  sides, so the pools' padding shows at every edge) and `io.y`, the block's output, its weights
  rounded to float32, as written.
- `toy_v8_det`: a detection model built from the YOLOv8 detection layer table at depth 0.33,
  width 0.125, as the package builds its released detectors (its pooling entry activated, as
  above), with 10 classes: a backbone 8 to 128 wide, the fusion's levels 32, 64 and 128 wide, and
  the tower head (box towers 64 wide, class towers 32). Its input is a `[2, 3, 64, 96]` batch, not
  square, so the levels are `8x12`, `4x6` and `2x3` and a transposed grid shows. Its weights are
  rounded to float16, as the release files store theirs. Two files:
  - `toy_v8_det.pt`: the model as the released checkpoints store theirs, a pickle whose `model` is
    the pickled module in float16;
  - `toy_v8_det.safetensors`: the answers (the block tests read their part's weights from the
    checkpoint), as `io.*`: `images`; `tap_0` to `tap_2`, the backbone
    outputs the fusion reads (layers 4, 6 and 9); `level_0` to `level_2`, the fusion's outputs
    (layers 15, 18 and 21); `box_0` to `box_2` and `class_0` to `class_2`, the head's raw maps
    per level (the box towers' 64 channels, the class towers' 10, before any decode); `decoded`,
    the package's decoded predictions (`[batch, 4 + classes, points]`, boxes as centre and size in
    input pixels, class scores after a sigmoid).
- `toy_11_det`: the same, from the YOLO11 detection layer table at depth 0.5, width 0.125 (YOLO11
  n's rule: the fusion's blocks narrow residual pairs, the last nested), its backbone ending in the
  pooling aggregation (entry activated, as the YOLO11 checkpoints carry it too) and the attention
  aggregation; the class towers depthwise. Its taps are layers 4, 6 and 10, its levels 16, 19
  and 22. `toy_11_det.pt` and `toy_11_det.safetensors`, as above.
- `toy_11_det_deep`: the same table at depth 1.0, its scale named `l`, so the package nests every
  cross-stage block's units (YOLO11 m, l and x's rule).
- `toy_26_det` and `toy_26_det_deep`: the same, from the YOLO26 detection layer table (its pooling
  aggregation's entry unactivated, its input added; the fusion's blocks nested; the last one a pair
  then an attention layer), with one bin and two copies of the towers. Their answers hold both
  copies' raw maps per level (`box_*` and `class_*` the first copy's, `box_o2o_*` and `class_o2o_*`
  the second's), `decoded` (the first copy's), and `top_k`, the head's own top-k selection of the
  second copy (its 10 best (point, class) pairs, `[batch, 10, 6]`: corners in input pixels, score,
  class).
- `toy_26_seg`: `toy_26_det`'s table with the YOLO26 segmentation head (8 mask coefficients, the
  prototype branch at the nominal 256 scaled, 32): its answers add each copy's raw mask-coefficient
  maps per level (`mask_*`, `mask_o2o_*`), `prototypes` (`[batch, 8, 16, 24]`, stride 4), and
  `top_k_masks`, the package's masks for the `top_k` rows (`[batch, 10, 64, 96]`, 0 or 1: the
  rows' coefficients over the prototypes, resized to the input, above 0, cropped to the boxes; as
  its predictor assembles them, in float32). An untrained head's direct distances make boxes whose
  corners cross, which crop every mask empty; the masks are cropped to `top_k_mask_boxes`
  instead, each row's box with its corners ordered on each axis.
- `toy_26_sem`: a semantic segmentation model from the YOLO26 semantic layer table at depth 0.5,
  width 0.125, 10 classes: the detection table's backbone and top-down pass only, and the class
  head on the finest level (a 3x3 conv block, a biased 1x1 conv to the classes; its training-only
  auxiliary head on the middle level is built and never run). Its answers: `images`, `tap_0` to
  `tap_2` (layers 4, 6 and 10), `level_0` to `level_2` (layers 16, 13 and 10: the finest first,
  the coarsest the backbone's last tap), `logits` (`[2, 10, 8, 12]`), and the package's class map
  of each image as a `50x60` source letterboxed into the `64x96` input: `class_map`
  (`[2, 50, 60]`, class indices; the logits resized to the input, cut to the content, resized to
  the source, arg-maxed, as its predictor does, in float32) and `class_map_margin`, each pixel's
  best logit less its runner-up there (a test skips the near ties).
- `toy_26_depth`: a depth model from the YOLO26 depth layer table at depth 0.5, width 0.125: the
  detection table's backbone and both passes, and the depth head on the three levels at a width of
  32 (the releases' 256 is not scaled): its laterals, its top-down sum with corner-aligned bilinear
  upsampling and refinements, its output convs with the transposed upsample, the clamp and the
  calibration, set to `a` 0.875, `b` 0.25 (the releases' identity `a` would hide a swap). Its
  answers: `images`, `tap_0` to `tap_2` (layers 4, 6 and 10), `level_0` to `level_2` (layers 16,
  19 and 22), `depth` (`[2, 1, 16, 24]`, stride 4, metres), and the package's depth map of each
  image as a `50x60` source stretched into the `64x96` input: `depth_map` (`[2, 50, 60]`; the map
  resized to the input, then to the source, bilinearly with aligned corners, as its predictor
  does, in float32).

The batch norms' gains, shifts and running statistics are random, so a misplaced norm shows. The
reference runs in float64 on the rounded weights.

Run from the repository root:

    /media/Data/bunsen-tmp/ultralytics/venv/bin/python -I \\
        validation/tools/agpl/gen_yolo_det_toy_fixtures.py

Pinned versions used to produce the committed fixtures: ultralytics 8.4.228, torch 2.15.0.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from ultralytics.nn.modules.block import SPPF  # noqa: E402
from ultralytics.nn.tasks import (  # noqa: E402
    DepthModel,
    DetectionModel,
    SegmentationModel,
    SemanticSegmentationModel,
)
from ultralytics.utils import ops  # noqa: E402

from toy_fixture import (  # noqa: E402
    TESTDATA,
    build,
    init_running_stats,
    init_weights,
    io_tensors,
    write,
)

OUT = TESTDATA / "yolo"

NORM_EPS = 1e-3
"""Every batch norm's epsilon in the YOLOv8 and YOLO11 detection checkpoints."""


def v8_pooling_aggregation() -> torch.nn.Module:
    """The pooling aggregation as the YOLOv8 detection checkpoints hold it: entry activated."""
    block = SPPF(32, 24, k=5)
    block.cv1.act = torch.nn.SiLU()
    return block


# Each block toy's seed is its position here: a new toy goes at the end.
TOYS = {
    "toy_v8_pooling_aggregation": (v8_pooling_aggregation, (2, 32, 9, 11)),
}

# The YOLOv8 detection layer table: the backbone (its residual units' shortcut on), the fusion's
# top-down then bottom-up pass (its units' shortcut off), and the tower head on three levels.
V8_DET_BACKBONE = [
    [-1, 1, "Conv", [64, 3, 2]],
    [-1, 1, "Conv", [128, 3, 2]],
    [-1, 3, "C2f", [128, True]],
    [-1, 1, "Conv", [256, 3, 2]],
    [-1, 6, "C2f", [256, True]],
    [-1, 1, "Conv", [512, 3, 2]],
    [-1, 6, "C2f", [512, True]],
    [-1, 1, "Conv", [1024, 3, 2]],
    [-1, 3, "C2f", [1024, True]],
    [-1, 1, "SPPF", [1024, 5]],
]
V8_DET_HEAD = [
    [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
    [[-1, 6], 1, "Concat", [1]],
    [-1, 3, "C2f", [512]],
    [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
    [[-1, 4], 1, "Concat", [1]],
    [-1, 3, "C2f", [256]],
    [-1, 1, "Conv", [256, 3, 2]],
    [[-1, 12], 1, "Concat", [1]],
    [-1, 3, "C2f", [512]],
    [-1, 1, "Conv", [512, 3, 2]],
    [[-1, 9], 1, "Concat", [1]],
    [-1, 3, "C2f", [1024]],
    [[15, 18, 21], 1, "Detect", ["nc"]],
]

# The YOLO11 detection layer table: YOLO11 classification's stages, the pooling aggregation, the
# attention aggregation; the fusion's cross-stage blocks residual, the last one nested.
V11_DET_BACKBONE = [
    [-1, 1, "Conv", [64, 3, 2]],
    [-1, 1, "Conv", [128, 3, 2]],
    [-1, 2, "C3k2", [256, False, 0.25]],
    [-1, 1, "Conv", [256, 3, 2]],
    [-1, 2, "C3k2", [512, False, 0.25]],
    [-1, 1, "Conv", [512, 3, 2]],
    [-1, 2, "C3k2", [512, True]],
    [-1, 1, "Conv", [1024, 3, 2]],
    [-1, 2, "C3k2", [1024, True]],
    [-1, 1, "SPPF", [1024, 5]],
    [-1, 2, "C2PSA", [1024]],
]
V11_DET_HEAD = [
    [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
    [[-1, 6], 1, "Concat", [1]],
    [-1, 2, "C3k2", [512, False]],
    [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
    [[-1, 4], 1, "Concat", [1]],
    [-1, 2, "C3k2", [256, False]],
    [-1, 1, "Conv", [256, 3, 2]],
    [[-1, 13], 1, "Concat", [1]],
    [-1, 2, "C3k2", [512, False]],
    [-1, 1, "Conv", [512, 3, 2]],
    [[-1, 10], 1, "Concat", [1]],
    [-1, 2, "C3k2", [1024, True]],
    [[16, 19, 22], 1, "Detect", ["nc"]],
]

# The YOLO26 detection layer table: YOLO11's, the pooling aggregation adding its input, the
# fusion's blocks nested, the last one a pair then an attention layer.
V26_DET_BACKBONE = V11_DET_BACKBONE[:9] + [
    [-1, 1, "SPPF", [1024, 5, 3, True]],
    [-1, 2, "C2PSA", [1024]],
]
V26_DET_HEAD = [
    [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
    [[-1, 6], 1, "Concat", [1]],
    [-1, 2, "C3k2", [512, True]],
    [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
    [[-1, 4], 1, "Concat", [1]],
    [-1, 2, "C3k2", [256, True]],
    [-1, 1, "Conv", [256, 3, 2]],
    [[-1, 13], 1, "Concat", [1]],
    [-1, 2, "C3k2", [512, True]],
    [-1, 1, "Conv", [512, 3, 2]],
    [[-1, 10], 1, "Concat", [1]],
    [-1, 1, "C3k2", [1024, True, 0.5, True]],
    [[16, 19, 22], 1, "Detect", ["nc"]],
]

# Each table with the layers whose outputs a fixture keeps: the fusion's taps, and its levels.
V8_DET = dict(backbone=V8_DET_BACKBONE, head=V8_DET_HEAD, taps=[4, 6, 9], levels=[15, 18, 21])
V11_DET = dict(backbone=V11_DET_BACKBONE, head=V11_DET_HEAD, taps=[4, 6, 10], levels=[16, 19, 22])
# YOLO26's pooling entry stays unactivated; its config asks for one bin and the second tower copy.
V26_DET = dict(
    backbone=V26_DET_BACKBONE,
    head=V26_DET_HEAD,
    taps=[4, 6, 10],
    levels=[16, 19, 22],
    activate_pool=False,
    cfg={"reg_max": 1, "end2end": True},
)

# The YOLO26 segmentation table: the detection table, its head the segmentation head (8 mask
# coefficients for a small toy; the prototype branch at the nominal 256).
V26_SEG = dict(
    V26_DET,
    head=V26_DET_HEAD[:-1] + [[[16, 19, 22], 1, "Segment26", ["nc", 8, 256]]],
    segment=True,
)

# Each model toy's seed is its position here: a new toy goes at the end. `size` names the scale:
# the package nests every cross-stage block's units at `m`, `l` and `x`.
MODEL_TOYS = {
    "toy_v8_det": dict(table=V8_DET, scale=[0.33, 0.125, 1024], shape=(2, 3, 64, 96)),
    "toy_11_det": dict(table=V11_DET, scale=[0.5, 0.125, 1024], shape=(2, 3, 64, 96)),
    "toy_11_det_deep": dict(table=V11_DET, scale=[1.0, 0.125, 512], shape=(2, 3, 64, 96), size="l"),
    "toy_26_det": dict(table=V26_DET, scale=[0.5, 0.125, 1024], shape=(2, 3, 64, 96)),
    "toy_26_det_deep": dict(table=V26_DET, scale=[1.0, 0.125, 512], shape=(2, 3, 64, 96), size="l"),
    "toy_26_seg": dict(table=V26_SEG, scale=[0.5, 0.125, 1024], shape=(2, 3, 64, 96)),
}

# The YOLO26 semantic segmentation table: the detection table's backbone and top-down pass, the
# class head on the finest level (its auxiliary head on the middle one).
V26_SEM = dict(
    backbone=V26_DET_BACKBONE,
    head=V26_DET_HEAD[:6] + [[[16, 13], 1, "SemanticSegment", ["nc"]]],
    taps=[4, 6, 10],
    levels=[16, 13, 10],
)

# The semantic toys, seeded after the model toys.
SEMANTIC_TOYS = {
    "toy_26_sem": dict(table=V26_SEM, scale=[0.5, 0.125, 1024], shape=(2, 3, 64, 96)),
}

# The source size a semantic toy's class map is of: letterboxed into the toy's input.
SEMANTIC_SOURCE = (50, 60)

# The YOLO26 depth table: the detection table's backbone and both passes, the depth head on the
# three levels, at a toy's width.
V26_DEPTH = dict(
    backbone=V26_DET_BACKBONE,
    head=V26_DET_HEAD[:-1] + [[[16, 19, 22], 1, "Depth", [32]]],
    taps=[4, 6, 10],
    levels=[16, 19, 22],
)

# The depth toys, seeded after the semantic toys.
DEPTH_TOYS = {
    "toy_26_depth": dict(table=V26_DEPTH, scale=[0.5, 0.125, 1024], shape=(2, 3, 64, 96)),
}

# The source size a depth toy's map is of: stretched into the toy's input.
DEPTH_SOURCE = (50, 60)

# The depth toys' calibration, `exp(a * log_depth + b)`: exact in float16.
DEPTH_CALIBRATION = (0.875, 0.25)

# How many (point, class) pairs a toy's top-k keeps.
TOY_TOP_K = 10


def norm_names(model: torch.nn.Module) -> set:
    """The parameter names of the model's batch norms."""
    names = set()
    for prefix, module in model.named_modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            names.update(f"{prefix}.{name}" for name, _ in module.named_parameters())
    return names


def set_norm_eps(model: torch.nn.Module, eps: float) -> None:
    """Sets every batch norm's epsilon."""
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eps = eps


def detector(table: dict, scale: list, size: str) -> torch.nn.Module:
    """A detection model from `table` at `scale` (named `size`), with 10 classes, its pooling
    entry (layer 9) activated unless the table says not."""
    cfg = {
        "nc": 10,
        "scales": {size: scale},
        "scale": size,
        "backbone": table["backbone"],
        "head": table["head"],
        **table.get("cfg", {}),
    }
    kind = SegmentationModel if table.get("segment") else DetectionModel
    model = kind(cfg, ch=3, nc=10, verbose=False)
    if table.get("activate_pool", True):
        model.model[9].cv1.act = torch.nn.SiLU()
    return model


def model_toys() -> None:
    """Writes each model toy: its checkpoint and its answers."""
    for i, (name, toy) in enumerate(MODEL_TOYS.items()):
        table = toy["table"]
        model = build(
            lambda: detector(table, toy["scale"], toy.get("size", "toy")), seed=8642 + i
        )
        norms = norm_names(model)
        init_weights(model, norm_bias=0.1, is_norm=lambda n: n in norms and n.endswith(".weight"))
        init_running_stats(model)
        # The bin table is fixed, never trained: the values 0..bins, as every release file stores
        # it. The seeded init drew it at random; restore it.
        head = model.model[-1]
        if head.reg_max > 1:
            bins = head.dfl.conv.weight
            with torch.no_grad():
                bins.copy_(torch.arange(bins.numel(), dtype=bins.dtype).view_as(bins))
        # The decoded predictions are the first copy's; the top-k, below, the second's.
        if hasattr(head, "one2one_cv2"):
            head.end2end = False
        # The release files store float16: the reference runs on the weights rounded to it.
        model = model.half().double().eval()

        torch.manual_seed(211 + i)
        images = torch.rand(*toy["shape"], dtype=torch.float64)

        layers = model.model
        kept = {}
        hooks = [
            layers[index].register_forward_hook(
                lambda _m, _i, out, key=key: kept.__setitem__(key, out)
            )
            for prefix, indices in (("tap", table["taps"]), ("level", table["levels"]))
            for key, index in ((f"{prefix}_{k}", index) for k, index in enumerate(indices))
        ]
        with torch.no_grad():
            decoded, raw = model(images)
        # A segmenter's decoded output carries its prototypes beside the predictions.
        prototypes = None
        if table.get("segment"):
            decoded, prototypes = decoded
        copies = (
            {"": raw["one2many"], "_o2o": raw["one2one"]} if "one2one" in raw else {"": raw}
        )
        # The hooks hold closures, which the checkpoint's pickle cannot.
        for hook in hooks:
            hook.remove()
        assert len(kept) == len(table["taps"]) + len(table["levels"]), sorted(kept)

        # The head returns its raw maps flattened over every level's points, finest level first,
        # each level row by row; its `feats` are its inputs, the levels. Each level's raw maps are
        # its slice of the points, reshaped back to its grid.
        io = {"images": images, **kept}
        start = 0
        for k, _ in enumerate(table["levels"]):
            batch, _, height, width = kept[f"level_{k}"].shape
            points = slice(start, start + height * width)
            for suffix, copy in copies.items():
                maps = [("box", copy["boxes"]), ("class", copy["scores"])]
                if prototypes is not None:
                    maps.append(("mask", copy["mask_coefficient"]))
                for key, flat in maps:
                    io[f"{key}{suffix}_{k}"] = flat[:, :, points].reshape(batch, -1, height, width)
            start += height * width
        assert start == decoded.shape[-1], (start, decoded.shape)
        io["decoded"] = decoded
        if prototypes is not None:
            io["prototypes"] = prototypes
        if "_o2o" in copies:
            head.end2end, head.max_det = True, TOY_TOP_K
            with torch.no_grad():
                top = model(images)
            top = top[0] if isinstance(top, (tuple, list)) else top
            if prototypes is not None:
                # The rows carry their mask coefficients after the box, score and class; the
                # predictor assembles their masks at the input's size, in float32.
                rows, protos = top
                io["top_k"] = rows[..., :6]
                corners = rows[..., :4]
                boxes = torch.cat(
                    [
                        torch.minimum(corners[..., :2], corners[..., 2:]),
                        torch.maximum(corners[..., :2], corners[..., 2:]),
                    ],
                    -1,
                )
                io["top_k_mask_boxes"] = boxes
                io["top_k_masks"] = torch.stack(
                    [
                        ops.process_mask(
                            protos[b].float(),
                            rows[b, :, 6:].float(),
                            boxes[b].float(),
                            images.shape[2:],
                            upsample=True,
                        ).double()
                        for b in range(rows.shape[0])
                    ]
                )
            else:
                io["top_k"] = top
            head.end2end, head.max_det = False, 1000
        write(OUT / f"{name}.safetensors", io_tensors(io))
        torch.save({"model": model.half(), "epoch": -1}, OUT / f"{name}.pt")
        print(name, {k: tuple(v.shape) for k, v in io.items()})


def semantic_toys() -> None:
    """Writes each semantic toy: its checkpoint and its answers."""
    import torch.nn.functional as F

    for i, (name, toy) in enumerate(SEMANTIC_TOYS.items()):
        table = toy["table"]
        cfg = {
            "nc": 10,
            "scales": {"toy": toy["scale"]},
            "scale": "toy",
            "backbone": table["backbone"],
            "head": table["head"],
        }
        model = build(
            lambda: SemanticSegmentationModel(cfg, ch=3, nc=10, verbose=False),
            seed=8642 + len(MODEL_TOYS) + i,
        )
        norms = norm_names(model)
        init_weights(model, norm_bias=0.1, is_norm=lambda n: n in norms and n.endswith(".weight"))
        init_running_stats(model)
        # The release files store float16: the reference runs on the weights rounded to it.
        model = model.half().double().eval()

        torch.manual_seed(211 + len(MODEL_TOYS) + i)
        images = torch.rand(*toy["shape"], dtype=torch.float64)

        kept = {}
        hooks = [
            model.model[index].register_forward_hook(
                lambda _m, _i, out, key=key: kept.__setitem__(key, out)
            )
            for prefix, indices in (("tap", table["taps"]), ("level", table["levels"]))
            for key, index in ((f"{prefix}_{k}", index) for k, index in enumerate(indices))
        ]
        with torch.no_grad():
            logits = model(images)
        for hook in hooks:
            hook.remove()
        assert len(kept) == len(table["taps"]) + len(table["levels"]), sorted(kept)

        # The predictor's class map, in float32: the logits to the input's size, then cut to the
        # source's span in the letterbox and resized to it; each pixel's best class.
        resized = F.interpolate(
            logits.float(), images.shape[2:], mode="bilinear", align_corners=False
        )
        source = ops.scale_masks(resized, SEMANTIC_SOURCE)
        top = source.topk(2, dim=1).values
        io = {
            "images": images,
            **kept,
            "logits": logits,
            "class_map": source.argmax(1).double(),
            "class_map_margin": (top[:, 0] - top[:, 1]).double(),
        }
        write(OUT / f"{name}.safetensors", io_tensors(io))
        torch.save({"model": model.half(), "epoch": -1}, OUT / f"{name}.pt")
        print(name, {k: tuple(v.shape) for k, v in io.items()})


def depth_toys() -> None:
    """Writes each depth toy: its checkpoint and its answers."""
    import torch.nn.functional as F

    for i, (name, toy) in enumerate(DEPTH_TOYS.items()):
        table = toy["table"]
        cfg = {
            "nc": 1,
            "scales": {"toy": toy["scale"]},
            "scale": "toy",
            "backbone": table["backbone"],
            "head": table["head"],
        }
        model = build(
            lambda: DepthModel(cfg, ch=3, verbose=False),
            seed=8642 + len(MODEL_TOYS) + len(SEMANTIC_TOYS) + i,
        )
        norms = norm_names(model)
        init_weights(model, norm_bias=0.1, is_norm=lambda n: n in norms and n.endswith(".weight"))
        init_running_stats(model)
        head = model.model[-1]
        head.cal_a.fill_(DEPTH_CALIBRATION[0])
        head.cal_b.fill_(DEPTH_CALIBRATION[1])
        # The release files store float16: the reference runs on the weights rounded to it.
        model = model.half().double().eval()

        torch.manual_seed(211 + len(MODEL_TOYS) + len(SEMANTIC_TOYS) + i)
        images = torch.rand(*toy["shape"], dtype=torch.float64)

        kept = {}
        hooks = [
            model.model[index].register_forward_hook(
                lambda _m, _i, out, key=key: kept.__setitem__(key, out)
            )
            for prefix, indices in (("tap", table["taps"]), ("level", table["levels"]))
            for key, index in ((f"{prefix}_{k}", index) for k, index in enumerate(indices))
        ]
        with torch.no_grad():
            depth = model(images)
        for hook in hooks:
            hook.remove()
        assert len(kept) == len(table["taps"]) + len(table["levels"]), sorted(kept)
        with torch.no_grad():
            log_depth = head.log_depth([kept[f"level_{k}"] for k in range(3)])
        clamped = float(((log_depth <= -4.0) | (log_depth >= 5.0)).double().mean())

        # The predictor's depth map, in float32: the map to the input's size, then to the
        # source's, each bilinear with aligned corners.
        resized = F.interpolate(
            depth.float(), images.shape[2:], mode="bilinear", align_corners=True
        )
        source = F.interpolate(resized, DEPTH_SOURCE, mode="bilinear", align_corners=True)
        io = {
            "images": images,
            **kept,
            "depth": depth,
            "depth_map": source[:, 0].double(),
        }
        write(OUT / f"{name}.safetensors", io_tensors(io))
        torch.save({"model": model.half(), "epoch": -1}, OUT / f"{name}.pt")
        print(name, {k: tuple(v.shape) for k, v in io.items()}, "clamped", clamped)


def main() -> None:
    model_toys()
    semantic_toys()
    depth_toys()
    for i, (name, (make, shape)) in enumerate(TOYS.items()):
        block = build(make, seed=3579 + i)
        set_norm_eps(block, NORM_EPS)
        norms = norm_names(block)
        init_weights(block, norm_bias=0.1, is_norm=lambda n: n in norms and n.endswith(".weight"))
        init_running_stats(block)
        # The fixture stores float32: the reference runs on the weights rounded to it.
        block = block.float().double().eval()

        torch.manual_seed(131 + i)
        x = torch.randn(*shape, dtype=torch.float64)
        with torch.no_grad():
            y = block(x)

        weights = {
            k: v.float().contiguous()
            for k, v in block.state_dict().items()
            if not k.endswith(".num_batches_tracked")
        }
        write(OUT / f"{name}.safetensors", weights, io_tensors({"x": x, "y": y}))
        print(name, tuple(y.shape), len(weights), "weights")


if __name__ == "__main__":
    main()
