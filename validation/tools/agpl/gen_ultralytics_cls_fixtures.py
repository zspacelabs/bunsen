# SPDX-License-Identifier: AGPL-3.0-only
"""Generate the YOLO classifier validation fixtures: the reference's answers on ImageNet's images.

This script imports the `ultralytics` package (AGPL-3.0), so it is AGPL-3.0 itself, and sits in
`validation/tools/agpl/` beside that licence. Nothing in bunsen's crates imports or derives from
it. It writes the fixtures `timm-model-validation` checks the `yolo-cls` kit's rows against, in
the same form as `validation/tools/gen_timm_fixtures.py` writes the timm rows'.

Reads the plan `timm-fixture-plan` writes for the rows (`timm-model-validation`'s docs), whose
files are bunsen's cache's own: each row's release file, and the first shard of ImageNet's
validation set (`timm/imagenet-1k-wds`, gated, pulled with the user's Hub token). Its first
`images` samples, `.jpg` and `.cls`, are the images.

For each eval transform the rows use, the package's own classification transform at the plan's
size (its shorter side resized with antialiasing, a centre crop, scaled to `[0, 1]`) makes the
preprocessed `[images, 3, h, w]` float32 batch from each image decoded to RGB, as the package's
predictor feeds it; the batch is written to the plan's `inputs` path, in the cache: local, never
committed, as it is pixels. The plan's transform must be the one bunsen states for that
transform (size, bilinear, crop 1.0, centre, mean 0, std 1); a row whose transform is another is
refused.

For each row, the release file's own pickled model, loaded by the package (its classes on the
path), runs in float64 on the CPU on that batch. The row's fixture (committed) is the logits (the
classifier's linear output, before its softmax) and the pre-logits features (the linear layer's
input) as float32. Its safetensors metadata holds the row, the input key and the SHA-256 of the
input batch's float32 bytes, the sample keys and their classes, the versions below, and the
release file's own facts: the version that saved it, its batch norms' epsilons, and its
activations' kinds.

Run from the repository root:

    cargo run -q --manifest-path validation/Cargo.toml -p timm-model-validation \\
        --features checkpoints --bin timm-fixture-plan \\
        ultralytics/yolov8n-cls ultralytics/yolov8s-cls ultralytics/yolov8m-cls \\
        ultralytics/yolov8l-cls ultralytics/yolov8x-cls \\
        ultralytics/yolo11n-cls ultralytics/yolo11s-cls ultralytics/yolo11m-cls \\
        ultralytics/yolo11l-cls ultralytics/yolo11x-cls \\
        ultralytics/yolo26n-cls ultralytics/yolo26s-cls ultralytics/yolo26m-cls \\
        ultralytics/yolo26l-cls ultralytics/yolo26x-cls \\
        > /media/Data/bunsen-tmp/ultralytics/plan.json
    /media/Data/bunsen-tmp/ultralytics/venv/bin/python -I \\
        validation/tools/agpl/gen_ultralytics_cls_fixtures.py /media/Data/bunsen-tmp/ultralytics/plan.json

Pinned versions used to produce the committed fixtures: ultralytics 8.4.228, torch 2.15.0,
Pillow (the venv's), safetensors 0.8.0. The package's analytics are off (`yolo settings
sync=False`).
"""

import hashlib
import io
import json
import pathlib
import sys
import tarfile

import PIL
import torch
import ultralytics
from PIL import Image
from safetensors.torch import save_file
from ultralytics.data.augment import classify_transforms

# The transform bunsen's rows state for the package's classification transform.
STATED = {
    "channels": 3,
    "interpolation": "Bilinear",
    "crop_pct": 1.0,
    "crop_mode": "Center",
    "mean": [0.0, 0.0, 0.0],
    "std": [1.0, 1.0, 1.0],
}


def first_samples(shard: str, n: int) -> list:
    """The first `n` samples of a webdataset shard: `(key, jpeg bytes, class)`, in tar order."""
    samples: dict = {}
    order: list = []
    with tarfile.open(shard) as tar:
        for member in tar:
            if not member.isfile():
                continue
            key, _, field = member.name.rpartition("/")[2].partition(".")
            if field not in ("jpg", "cls"):
                continue
            if key not in samples:
                if len(order) == n:
                    break
                order.append(key)
                samples[key] = {}
            samples[key][field] = tar.extractfile(member).read()
    return [(k, samples[k]["jpg"], int(samples[k]["cls"].decode().strip())) for k in order]


def reference_transform(t: dict):
    """The package's classification transform at the plan's size, once the plan's transform is
    checked to be the one bunsen states for it."""
    stated = {k: t[k] for k in STATED}
    if stated != STATED or t["size"][0] != t["size"][1]:
        raise SystemExit(f"not the package's classification transform: {t}")
    return classify_transforms(size=t["size"][0])


def facts(model: torch.nn.Module) -> dict:
    """The release file's facts its tensors don't carry: its batch norms' epsilons and its
    activations' kinds, each as the sorted set of what the model holds."""
    eps = sorted({m.eps for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)})
    acts = sorted(
        {
            type(m.act).__name__
            for m in model.modules()
            if isinstance(getattr(m, "act", None), torch.nn.Module)
        }
    )
    return {"norm_eps": json.dumps(eps), "acts": json.dumps(acts)}


def main(plan_path: str) -> None:
    plan = json.loads(pathlib.Path(plan_path).read_text())
    samples = first_samples(plan["shard"], plan["images"])
    keys = [k for k, _, _ in samples]
    labels = [str(c) for _, _, c in samples]
    versions = {
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "pillow": PIL.__version__,
    }

    inputs: dict = {}
    for row in plan["rows"]:
        key = row["input_key"]
        if key in inputs:
            continue
        transform = reference_transform(row["transform"])
        batch = torch.stack(
            [transform(Image.open(io.BytesIO(jpg)).convert("RGB")) for _, jpg, _ in samples]
        ).to(torch.float32).contiguous()
        path = pathlib.Path(row["inputs"])
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({"inputs": batch}, str(path), metadata={"input_key": key, **versions})
        sha = hashlib.sha256(batch.numpy().tobytes()).hexdigest()
        inputs[key] = (batch, sha)
        print("inputs", key, tuple(batch.shape), sha[:16], path)

    for row in plan["rows"]:
        batch, sha = inputs[row["input_key"]]
        # The release file is a pickled module: it needs the full unpickler. The files are the
        # release's own, pinned by digest in the catalog and checked by bunsen's cache.
        checkpoint = torch.load(row["checkpoint"], map_location="cpu", weights_only=False)
        model = checkpoint["model"].to(torch.float64).eval()
        linear = model.model[-1].linear
        seen = {}
        hooks = [
            linear.register_forward_pre_hook(lambda _m, args: seen.__setitem__("pre", args[0])),
            linear.register_forward_hook(lambda _m, _i, out: seen.__setitem__("logits", out)),
        ]
        with torch.no_grad():
            model(batch.to(torch.float64))
        for hook in hooks:
            hook.remove()
        logits, pre_logits = seen["logits"], seen["pre"]
        assert logits.shape == (len(samples), row["classes"]), logits.shape
        tensors = {
            "logits": logits.to(torch.float32).contiguous(),
            "pre_logits": pre_logits.to(torch.float32).contiguous(),
        }
        metadata = {
            "row": row["row"],
            "input_key": row["input_key"],
            "input_sha256": sha,
            "keys": json.dumps(keys),
            "labels": json.dumps(labels),
            "saved_by": str(checkpoint.get("version")),
            **facts(model),
            **versions,
        }
        path = pathlib.Path(row["fixture"])
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(path), metadata=metadata)
        top1 = logits.argmax(1).tolist()
        hits = sum(int(t == int(c)) for t, c in zip(top1, labels))
        print(
            row["row"], "top1", top1, f"{hits}/{len(labels)} correct", path.name,
            "eps", metadata["norm_eps"], "acts", metadata["acts"],
        )


if __name__ == "__main__":
    main(sys.argv[1])
