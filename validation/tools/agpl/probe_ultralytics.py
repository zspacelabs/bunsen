# SPDX-License-Identifier: AGPL-3.0-only
"""Probe Ultralytics checkpoints: what a bunsen port needs to know about each one.

This script imports the `ultralytics` package (AGPL-3.0), so it is AGPL-3.0 itself. It sits in
`validation/tools/agpl/`, beside that licence. Nothing in bunsen's crates imports or derives from it.
It is a black-box instrument: it loads a released checkpoint and runs it, and writes down what it
observes as JSON. The YOLO port's spec (`scratch/yolo26/SPEC.md`) is written from these
observations, not from the package's source.

Three modes, each over one or more checkpoint files:

- `listing`: the checkpoint's own facts.
  - The pickle's top-level keys, and the version, date and licence that saved it.
  - The training arguments that shape inference: the task, the image size, and so on.
  - The model's layer table: each layer's index, its inputs, its kind, its parameter count.
  - Its strides and its class names.
  - Every tensor in the state dict, with its shape and dtype.
  - Every module's kind (a shared instance under each of its names), and the facts its
    parameters do not carry: each norm's epsilon and momentum, each block's own activation,
    whether a residual unit adds its input, each conv's stride, padding, dilation and groups,
    each upsample's scale and mode.
  - The last layer's own attributes (a detection head's class, bin and level counts, its
    strides, its bin table), and the class-level switches the pinned package runs it under.
- `boundaries`: the model run on a fixed seeded input at its training image size, in float32
  and eval mode. For every layer of its layer table, it records the output's shape and
  summary statistics; then the same for the final outputs (a classification model's
  probabilities and logits; any other task's output as it is nested, a detection model's
  decoded predictions and raw maps). For a classification model it also records the
  preprocessing the package builds for that image size, as the transform's own description.
- `predict`: the package's own predictor at its defaults over real images (`--images`). Per
  image: the source size, the input tensor the predictor built (shape and statistics), and the
  selected detections (corners in source pixels, confidence, class), a semantic model's class
  map (shape, per-class counts) or a depth model's map (shape, statistics); and the predictor's
  arguments (image size, thresholds, the detection cap, padding mode).

Pinned versions (the venv `/media/Data/bunsen-tmp/ultralytics/venv`): ultralytics 8.4.228,
torch 2.15.0 (CPU), Python 3.14. The package's analytics are turned off in its settings
(`yolo settings sync=False`) before any run.

Run (the checkpoints are the `ultralytics/assets` release `v8.4.0` files, checked against
their published sha256 digests):

    /media/Data/bunsen-tmp/ultralytics/venv/bin/python -I \\
        validation/tools/agpl/probe_ultralytics.py listing --out scratch/yolo26/probe \\
        /media/Data/bunsen-tmp/ultralytics/checkpoints/*-cls.pt

    /media/Data/bunsen-tmp/ultralytics/venv/bin/python -I \\
        validation/tools/agpl/probe_ultralytics.py predict --out scratch/yolo26/probe \\
        /media/Data/bunsen-tmp/ultralytics/checkpoints/yolov8?.pt \\
        --images crates/dev/bunsen-test-images/testdata/*.jpg
"""

import argparse
import json
import pathlib
import sys

import torch


def tensor_stats(t: torch.Tensor) -> dict:
    """A tensor's shape and summary statistics, in float64."""
    x = t.detach().to(torch.float64)
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype).removeprefix("torch."),
        "mean": x.mean().item(),
        "std": x.std().item() if x.numel() > 1 else 0.0,
        "min": x.min().item(),
        "max": x.max().item(),
        "abs_sum": x.abs().sum().item(),
        "first": x.flatten()[:8].tolist(),
    }


def stats_tree(value):
    """Summary statistics of every tensor in an output, keeping its nesting."""
    if isinstance(value, torch.Tensor):
        return tensor_stats(value)
    if isinstance(value, dict):
        return {str(k): stats_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [stats_tree(v) for v in value]
    return jsonable(value)


def jsonable(value):
    """A JSON-safe rendering of a checkpoint value."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, torch.Tensor):
        record = {"tensor": list(value.shape), "dtype": str(value.dtype)}
        # A small tensor (a model's strides, a frozen bin table) is a fact: record its values.
        if value.numel() <= 64:
            record["values"] = value.detach().flatten().tolist()
        return record
    return repr(value)


def load(path: pathlib.Path) -> dict:
    """The checkpoint's pickle: a dict whose `model` is the pickled module."""
    # The checkpoint is a pickled module, so it needs the full unpickler; the files are the
    # release's own, checked against their published digests.
    return torch.load(path, map_location="cpu", weights_only=False)


def module_facts(model: torch.nn.Module) -> list:
    """Each module's kind and the facts its parameters do not carry."""
    facts = []
    # A module instance shared by several parents is listed once, under its first name; so each
    # module's own `act` (often one shared activation) is recorded on the module itself.
    for name, module in model.named_modules(remove_duplicate=False):
        entry = {"name": name, "kind": type(module).__name__}
        act = getattr(module, "act", None)
        if isinstance(act, torch.nn.Module):
            entry["act"] = type(act).__name__
        # A residual unit's switch: whether it adds its input.
        add = getattr(module, "add", None)
        if isinstance(add, bool):
            entry["add"] = add
        if isinstance(module, torch.nn.Upsample):
            entry.update({"scale_factor": jsonable(module.scale_factor), "mode": module.mode})
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            entry["eps"] = module.eps
            entry["momentum"] = module.momentum
        elif isinstance(module, torch.nn.Conv2d):
            entry.update(
                {
                    "in": module.in_channels,
                    "out": module.out_channels,
                    "kernel": list(module.kernel_size),
                    "stride": list(module.stride),
                    "padding": jsonable(module.padding),
                    "dilation": list(module.dilation),
                    "groups": module.groups,
                    "bias": module.bias is not None,
                }
            )
        elif isinstance(module, torch.nn.MaxPool2d):
            entry.update(
                {
                    "kernel": jsonable(module.kernel_size),
                    "stride": jsonable(module.stride),
                    "padding": jsonable(module.padding),
                    "ceil_mode": module.ceil_mode,
                }
            )
        elif isinstance(module, torch.nn.Linear):
            entry.update({"in": module.in_features, "out": module.out_features})
        elif isinstance(module, torch.nn.Dropout):
            entry["p"] = module.p
        facts.append(entry)
    return facts


def layer_table(model: torch.nn.Module) -> list:
    """The model's layer table: each layer's index, inputs, kind and parameter count."""
    layers = []
    for layer in model.model:
        layers.append(
            {
                "index": getattr(layer, "i", None),
                "from": jsonable(getattr(layer, "f", None)),
                "kind": type(layer).__name__,
                "params": sum(p.numel() for p in layer.parameters()),
            }
        )
    return layers


def head_facts(head: torch.nn.Module) -> dict:
    """The last layer's own attributes: its scalar settings and its small tensors.

    A detection head's class count, bin count, level count, strides, and its export and
    selection switches live here, not in its parameters.
    """
    facts = {"kind": type(head).__name__}
    for name, value in sorted(vars(head).items()):
        if name.startswith("_") or name == "training":
            continue
        if isinstance(value, (str, int, float, bool)) or value is None:
            facts[name] = value
        elif isinstance(value, torch.Tensor):
            facts[name] = jsonable(value)
        elif isinstance(value, (list, tuple)) and all(
            isinstance(v, (str, int, float, bool)) for v in value
        ):
            facts[name] = list(value)
    # Settings the pinned package's class supplies where the pickled instance has none: an old
    # checkpoint's head is run with the class defaults of the code that loads it.
    for name in dir(type(head)):
        if name.startswith("_") or name in facts or name in ("training", "dump_patches"):
            continue
        value = getattr(type(head), name, None)
        if isinstance(value, (str, int, float, bool)) and not isinstance(value, type):
            facts[f"class:{name}"] = value
    for name, buffer in head.named_buffers(recurse=False):
        facts[f"buffer:{name}"] = jsonable(buffer)
    # The binned-distance head's bin values are a parameter of a child (`dfl`) that training never
    # updates; the checkpoints store every parameter without gradients, so it is named here
    # rather than found by that flag.
    bins = getattr(head, "dfl", None)
    if isinstance(bins, torch.nn.Module):
        facts["bins"] = {
            "kind": type(bins).__name__,
            "params": {name: jsonable(p) for name, p in bins.named_parameters()},
        }
    return facts


def listing(path: pathlib.Path) -> dict:
    """The `listing` mode's record of one checkpoint."""
    ckpt = load(path)
    model = ckpt["model"]
    names = getattr(model, "names", None)
    return {
        "file": path.name,
        "keys": sorted(ckpt.keys()),
        "saved": {k: jsonable(ckpt.get(k)) for k in ("version", "date", "license", "docs")},
        "train_args": {
            k: jsonable(v)
            for k, v in (ckpt.get("train_args") or {}).items()
            if k in ("task", "model", "imgsz", "data", "nc", "single_cls", "rect", "half")
        },
        "model_kind": type(model).__name__,
        "model_dtype": str(next(model.parameters()).dtype),
        "yaml": jsonable(getattr(model, "yaml", None)),
        "stride": jsonable(getattr(model, "stride", None)),
        "task": getattr(model, "task", None),
        "num_names": len(names) if names is not None else None,
        "names_head": jsonable(dict(list(names.items())[:5])) if isinstance(names, dict) else None,
        "layers": layer_table(model),
        "head": head_facts(model.model[-1]),
        "state_dict": [
            {"name": k, "shape": list(v.shape), "dtype": str(v.dtype).removeprefix("torch.")}
            for k, v in model.state_dict().items()
        ],
        "modules": module_facts(model),
    }


def boundaries(path: pathlib.Path, seed: int) -> dict:
    """The `boundaries` mode's record of one checkpoint."""
    ckpt = load(path)
    model = ckpt["model"].float().eval()
    imgsz = (ckpt.get("train_args") or {}).get("imgsz", 224)
    size = imgsz if isinstance(imgsz, int) else imgsz[0]
    generator = torch.Generator().manual_seed(seed)
    x = torch.rand(1, 3, size, size, generator=generator)
    records = []
    hooks = [
        layer.register_forward_hook(
            lambda module, _inputs, output, i=i: records.append(
                {
                    "index": i,
                    "kind": type(module).__name__,
                    "output": stats_tree(output),
                }
            )
        )
        for i, layer in enumerate(model.model)
    ]
    with torch.no_grad():
        out = model(x)
    for hook in hooks:
        hook.remove()
    # An older pickle has no `task` attribute; its training arguments name the task.
    task = getattr(model, "task", None) or (ckpt.get("train_args") or {}).get("task")
    record = {
        "file": path.name,
        "task": task,
        "input": {"shape": list(x.shape), "seed": seed, "distribution": "uniform [0, 1)"},
        "input_stats": tensor_stats(x),
        "layers": records,
    }
    if task == "classify":
        # In eval, a classification model returns its probabilities and its logits; record each.
        outputs = {"probabilities": out[0], "logits": out[1]}
        record["outputs"] = {name: tensor_stats(t) for name, t in outputs.items()}
        record["top5"] = torch.topk(out[1].flatten(), 5).indices.tolist()
        try:
            from ultralytics.data.augment import classify_transforms

            record["classify_transform"] = repr(classify_transforms(size=size))
        # Recorded, not raised: the probe reports what it sees.
        except Exception as e:  # noqa: BLE001
            record["classify_transform"] = f"unavailable: {e!r}"
    else:
        # Other tasks return a nesting of tensors (a detection head: its decoded predictions and
        # its raw maps per level); record it as it is.
        record["outputs"] = stats_tree(out)
    return record


def predict(path: pathlib.Path, images: list) -> dict:
    """The `predict` mode's record of one checkpoint over real images.

    Runs the package's own predictor at its defaults, and records, per image: the source size;
    the input tensor the predictor built from it (its shape and statistics); the selected
    detections (corners in source pixels, confidence, class), for a semantic model the class map's
    shape and per-class pixel counts, or for a depth model the depth map's shape and statistics; and
    the predictor's arguments that shape them.
    """
    import numpy as np
    from PIL import Image
    from ultralytics import YOLO

    model = YOLO(str(path))
    results = []
    for image_path in images:
        rgb = np.asarray(Image.open(image_path).convert("RGB"))
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        [result] = model.predict(bgr, verbose=False)
        predictor = model.predictor
        tensor = predictor.preprocess([bgr])
        record = {
            "image": pathlib.Path(image_path).name,
            "source_hw": list(rgb.shape[:2]),
            "input_tensor": tensor_stats(tensor),
        }
        boxes = result.boxes
        if boxes is not None:
            record["detections"] = [
                {"xyxy": xyxy, "conf": conf, "cls": int(cls)}
                for xyxy, conf, cls in zip(
                    boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()
                )
            ]
        class_map = getattr(result, "semantic_mask", None)
        if class_map is not None:
            # A semantic model's class map: its shape, dtype and each class's pixel count.
            data = getattr(class_map, "data", class_map)
            ids, counts = torch.unique(torch.as_tensor(data), return_counts=True)
            record["class_map"] = {
                "shape": list(data.shape),
                "dtype": str(data.dtype),
                "counts": {int(i): int(c) for i, c in zip(ids.tolist(), counts.tolist())},
            }
        depth = getattr(result, "depth", None)
        if depth is not None:
            # A depth model's map: its shape, dtype and statistics.
            data = torch.as_tensor(getattr(depth, "data", depth))
            record["depth_map"] = tensor_stats(data)
        results.append(record)
    args = vars(model.predictor.args)
    return {
        "file": path.name,
        "predictor": type(model.predictor).__name__,
        "args": {
            k: jsonable(args.get(k))
            for k in (
                "imgsz", "conf", "iou", "max_det", "agnostic_nms", "classes", "half", "rect",
                "end2end", "augment",
            )
            if k in args
        },
        "letterbox": jsonable(
            {k: v for k, v in vars(getattr(model.predictor, "letterbox", object())).items()
             if not k.startswith("_")}
        ) if hasattr(model.predictor, "letterbox") else None,
        "images": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("mode", choices=["listing", "boundaries", "predict"])
    parser.add_argument("checkpoints", nargs="+", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--images", nargs="*", type=pathlib.Path, default=[], help="the `predict` mode's images"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.checkpoints:
        if args.mode == "listing":
            record = listing(path)
        elif args.mode == "boundaries":
            record = boundaries(path, args.seed)
        else:
            record = predict(path, args.images)
        target = args.out / f"{path.stem}.{args.mode}.json"
        target.write_text(json.dumps(record, indent=1) + "\n")
        print(f"{path.name}: {target}", file=sys.stderr)


if __name__ == "__main__":
    main()
