# SPDX-License-Identifier: AGPL-3.0-only
"""Probe Ultralytics checkpoints: what a bunsen port needs to know about each one.

This script imports the `ultralytics` package (AGPL-3.0), so it is AGPL-3.0 itself. It sits in
`validation/tools/agpl/`, beside that licence. Nothing in bunsen's crates imports or derives from it.
It is a black-box instrument: it loads a released checkpoint and runs it, and writes down what it
observes as JSON. The YOLO port's spec (`scratch/yolo26/SPEC.md`) is written from these
observations, not from the package's source.

Two modes, each over one or more checkpoint files:

- `listing`: the checkpoint's own facts.
  - The pickle's top-level keys, and the version, date and licence that saved it.
  - The training arguments that shape inference: the task, the image size, and so on.
  - The model's layer table: each layer's index, its inputs, its kind, its parameter count.
  - Its strides and its class names.
  - Every tensor in the state dict, with its shape and dtype.
  - Every module's kind (a shared instance under each of its names), and the facts its
    parameters do not carry: each norm's epsilon and momentum, each block's own activation, each
    conv's stride, padding, dilation and groups.
- `boundaries`: the model run on a fixed seeded input at its training image size, in float32
  and eval mode. For every layer of its layer table, it records the output's shape and
  summary statistics; then the same for the final outputs (a classification model's
  probabilities and logits). It also records the classification
  preprocessing the package builds for that image size, as the transform's own description.

Pinned versions (the venv `/media/Data/bunsen-tmp/ultralytics/venv`): ultralytics 8.4.228,
torch 2.15.0 (CPU), Python 3.14. The package's analytics are turned off in its settings
(`yolo settings sync=False`) before any run.

Run (the checkpoints are the `ultralytics/assets` release `v8.4.0` files, checked against
their published sha256 digests):

    /media/Data/bunsen-tmp/ultralytics/venv/bin/python -I \\
        validation/tools/agpl/probe_ultralytics.py listing --out scratch/yolo26/probe \\
        /media/Data/bunsen-tmp/ultralytics/checkpoints/*-cls.pt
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


def jsonable(value):
    """A JSON-safe rendering of a checkpoint value."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, torch.Tensor):
        return {"tensor": list(value.shape), "dtype": str(value.dtype)}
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
                    "output": tensor_stats(output)
                    if isinstance(output, torch.Tensor)
                    else [tensor_stats(o) for o in output if isinstance(o, torch.Tensor)],
                }
            )
        )
        for i, layer in enumerate(model.model)
    ]
    with torch.no_grad():
        out = model(x)
    for hook in hooks:
        hook.remove()
    # In eval, a classification model returns its probabilities and its logits; record each.
    outputs = {"output": out} if isinstance(out, torch.Tensor) else {"probabilities": out[0], "logits": out[1]}
    final = outputs.get("logits", out)

    transform = None
    try:
        from ultralytics.data.augment import classify_transforms

        transform = repr(classify_transforms(size=size))
    except Exception as e:  # noqa: BLE001 - recorded, not raised: the probe reports what it sees
        transform = f"unavailable: {e!r}"
    return {
        "file": path.name,
        "input": {"shape": list(x.shape), "seed": seed, "distribution": "uniform [0, 1)"},
        "input_stats": tensor_stats(x),
        "layers": records,
        "outputs": {name: tensor_stats(t) for name, t in outputs.items()},
        "top5": torch.topk(final.flatten(), 5).indices.tolist(),
        "classify_transform": transform,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("mode", choices=["listing", "boundaries"])
    parser.add_argument("checkpoints", nargs="+", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.checkpoints:
        record = listing(path) if args.mode == "listing" else boundaries(path, args.seed)
        target = args.out / f"{path.stem}.{args.mode}.json"
        target.write_text(json.dumps(record, indent=1) + "\n")
        print(f"{path.name}: {target}", file=sys.stderr)


if __name__ == "__main__":
    main()
