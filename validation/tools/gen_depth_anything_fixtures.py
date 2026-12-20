#!/usr/bin/env python3
"""Generate the Depth Anything validation fixtures: the reference's answers on the photos.

The reference is `transformers`' own `DepthAnythingForDepthEstimation` and `DPTImageProcessor`
(Apache-2.0). It writes the fixtures `depth-model-validation` checks the `depth_anything` kit's
rows against (the family `depth::dense_prediction::depth_anything`).

Reads the plan `depth-fixture-plan` writes (`depth-model-validation`'s docs): each row's
checkpoint (`model.safetensors`) and `config.json`, in bunsen's cache, and the committed CC0
photos of `crates/dev/bunsen-test-images`. The plan holds the YOLO depth rows too; this script
takes the rows of its family (`"family": "depth_anything"`) alone.

Per photo, `DPTImageProcessor` at the `-hf` repos' `preprocessor_config.json` (`PROCESSOR`: the
nine repos' files, relative and metric, are the same) reads the photo as Pillow decodes it (RGB)
and builds its input: the aspect kept, each side a multiple of 14 near 518 (the scale nearer 1,
each side rounded), Pillow's bicubic, divided by 255, normalized by the ImageNet mean and std.
Every row's plan transform must be the one bunsen states for it (`STATED`); a row whose
transform is another is refused. The inputs, `input_<photo>` `[1, 3, h, w]` float32, are written to the plan's `inputs`
path, in the cache: local, never committed, as they are pixels. Every row of the same input key
must build the same inputs.

For each row, the model is loaded from the checkpoint by `from_pretrained` (eager attention) and
runs in float64 on the CPU on each input (`predict`). Its `predicted_depth` is the relative
inverse depth (a `relative` head) or the depth in metres (a `metric` head) at the input's size,
`[1, h, w]`. The source's depth map is the processor's
`post_process_depth_estimation` of it at the photo's size (bicubic, half-pixel), in float64. The
row's fixture (committed) holds, per photo (`summaries`):

- `map_stats_<photo>` (float32 `[4]`): the model's map's mean, standard deviation (population),
  least and greatest value;
- `map_pooled_<photo>` (float32 `[h / 14, w / 14]`): the model's map averaged over `14x14` blocks
  (the patch: every side divides);
- `source_stats_<photo>` (float32 `[3]`): the source's depth map's mean, least and greatest value;
- `source_samples_<photo>` (float32 `[32, 32]`): the source's depth map at a `32x32` grid of
  pixels, row `(i * (H - 1) + 15) // 31` and column `(j * (W - 1) + 15) // 31` for `i, j` in
  `0..32` (the corners included).

The model's own float32 run on the same input, post-processed the same way, is checked against
the float64 one: every value of both maps within `AGREE` of the float64 map's greatest value.

Its safetensors metadata holds the row, the input key and each input's SHA-256 (of its float32
bytes) and size, each map's size, the photos' files and sizes, the pool and grid, the float32
run's agreement, the versions below, and the config's facts (`facts`).

Another precision's reference slots in beside the float64 one: `predict` takes the device, the
dtype and an autocast dtype (`torch.autocast(device, dtype)`, as upstream infers in fp16 by
default), and `summaries` reads any run's `predicted_depth`; a half-precision fixture is the
same summaries of `predict(model, x, "cuda", torch.float32, torch.float16)`, written beside the
float64 one.

Run from the repository root:

    cargo run -q --manifest-path validation/Cargo.toml -p depth-model-validation \\
        --features checkpoints --bin depth-fixture-plan \\
        > /media/Data/bunsen-tmp/stackD/sd-dav2-rows/plan-depth.json
    /media/Data/bunsen-tmp/stackD/sd-depth-card/venv/bin/python -I \\
        validation/tools/gen_depth_anything_fixtures.py \\
        /media/Data/bunsen-tmp/stackD/sd-dav2-rows/plan-depth.json

The venv: `python3 -m venv venv`, then `venv/bin/pip install --index-url
https://download.pytorch.org/whl/cpu torch==2.15.0+cpu torchvision==0.29.2+cpu` and `pip install
transformers==5.22.1 pillow==13.0.0 safetensors==0.8.0 numpy`.

Pinned versions used to produce the committed fixtures: transformers 5.22.1, torch 2.15.0+cpu,
torchvision 0.29.2+cpu, Pillow 13.0.0, safetensors 0.8.0, Python 3.14.
"""

import contextlib
import hashlib
import json
import pathlib
import sys
import tempfile

import PIL
import safetensors
import torch
import torch.nn.functional as F
import transformers
from PIL import Image
from safetensors.torch import save_file
from transformers import DepthAnythingForDepthEstimation, DPTImageProcessor

# The plan's rows of this family.
FAMILY = "depth_anything"

# Every value of the float32 run's maps is within this of the float64 map's greatest value.
AGREE = 1e-4

# The model's map is averaged over blocks of this side (the patch) for the fixture.
POOL = 14

# The source's depth map is sampled on a grid of this side.
GRID = 32

# The `-hf` repos' `preprocessor_config.json` (the relative and the metric repos' are the same).
PROCESSOR = {
    "do_resize": True,
    "size": {"height": 518, "width": 518},
    "keep_aspect_ratio": True,
    "ensure_multiple_of": 14,
    "resample": 3,
    "do_rescale": True,
    "rescale_factor": 1 / 255,
    "do_normalize": True,
    "image_mean": [0.485, 0.456, 0.406],
    "image_std": [0.229, 0.224, 0.225],
    "do_pad": False,
}

# The transform bunsen's rows state for `PROCESSOR`.
STATED = {
    "channels": 3,
    "size": [518, 518],
    "interpolation": "Bicubic",
    "crop_pct": 1.0,
    "crop_mode": {"FitMultiple": {"multiple": 14, "rule": "Nearest"}},
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}


def sha256(t: torch.Tensor) -> str:
    """The SHA-256 of a CPU tensor's bytes."""
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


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
        raise SystemExit(f"not the -hf repos' DPT transform: {t}")


def load_model(row: dict) -> DepthAnythingForDepthEstimation:
    """The row's model, from its checkpoint and `config.json`, by `from_pretrained` (which
    renames the checkpoint's names as it loads), in float64, eager attention, in eval mode. Every
    checkpoint tensor is claimed and every parameter loaded."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        (root / "config.json").symlink_to(row["config"])
        (root / "model.safetensors").symlink_to(row["checkpoint"])
        model, info = DepthAnythingForDepthEstimation.from_pretrained(
            root,
            dtype=torch.float32,
            attn_implementation="eager",
            output_loading_info=True,
        )
    unloaded = {k: v for k, v in info.items() if v and k != "mismatched_keys"}
    assert not unloaded and not info.get("mismatched_keys"), (row["row"], info)
    return model.eval()


def predict(
    model: torch.nn.Module,
    x: torch.Tensor,
    device: str,
    dtype: torch.dtype,
    autocast: torch.dtype = None,
) -> torch.Tensor:
    """The model's `predicted_depth` (`[1, h, w]`, back on the CPU) of input `x` on `device`, the
    model and the input in `dtype`, under `torch.autocast(device, autocast)` when one is
    given."""
    model = model.to(device=device, dtype=dtype)
    x = x.to(device=device, dtype=dtype)
    scope = (
        torch.autocast(device, dtype=autocast) if autocast is not None else contextlib.nullcontext()
    )
    with torch.no_grad(), scope:
        depth = model(pixel_values=x).predicted_depth
    return depth.cpu()


def source_map(
    processor: DPTImageProcessor, depth: torch.Tensor, source_hw: tuple
) -> torch.Tensor:
    """The processor's depth map of `depth` (`[1, h, w]`) at the source's size, in its dtype:
    `post_process_depth_estimation` (bicubic, half-pixel). Returns `[H, W]`."""

    class Output:
        predicted_depth = depth

    [result] = processor.post_process_depth_estimation(Output(), target_sizes=[source_hw])
    return result["predicted_depth"]


def grid(side: int) -> list:
    """The `GRID` sample positions along a side of `side` pixels, corners included."""
    return [(i * (side - 1) + (GRID - 1) // 2) // (GRID - 1) for i in range(GRID)]


def summaries(
    processor: DPTImageProcessor, stem: str, depth: torch.Tensor, source_hw: tuple
) -> dict:
    """One photo's fixture tensors of a run's `depth` (`[1, h, w]`)."""
    ours = source_map(processor, depth, source_hw)
    rows, cols = grid(source_hw[0]), grid(source_hw[1])
    return {
        f"map_stats_{stem}": torch.stack(
            [depth.mean(), depth.std(correction=0), depth.min(), depth.max()]
        ),
        f"map_pooled_{stem}": F.avg_pool2d(depth[None], POOL)[0, 0],
        f"source_stats_{stem}": torch.stack([ours.mean(), ours.min(), ours.max()]),
        f"source_samples_{stem}": ours[rows][:, cols],
    }


def facts(model: DepthAnythingForDepthEstimation) -> dict:
    """The config's facts the checks hold the card to: the taps (`out_indices`), the patch, the
    encoder's width, the neck's, fusion's and head's widths, the reassemble factors and the
    head's kind."""
    c = model.config
    return {
        "out_indices": json.dumps(list(c.backbone_config.out_indices)),
        "patch_size": str(c.backbone_config.patch_size),
        "hidden_size": str(c.backbone_config.hidden_size),
        "neck_hidden_sizes": json.dumps(list(c.neck_hidden_sizes)),
        "fusion_hidden_size": str(c.fusion_hidden_size),
        "head_hidden_size": str(c.head_hidden_size),
        "reassemble_factors": json.dumps([float(f) for f in c.reassemble_factors]),
        "depth_estimation_type": str(c.depth_estimation_type),
    }


def save(path: pathlib.Path, tensors: dict, metadata: dict) -> None:
    """Writes `tensors` (float32) with `metadata` to `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.to(torch.float32).contiguous() for k, v in tensors.items()},
        str(path),
        metadata=metadata,
    )


def main(plan_path: str) -> None:
    plan = json.loads(pathlib.Path(plan_path).read_text())
    photos = plan["images"]
    sources = {}
    for photo in photos:
        data = pathlib.Path(photo["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != photo["sha256"]:
            raise SystemExit(f"{photo['path']}: not the committed photo")
        sources[photo["stem"]] = Image.open(photo["path"]).convert("RGB")
    versions = {
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "pillow": PIL.__version__,
        "safetensors": safetensors.__version__,
    }
    processor = DPTImageProcessor(**PROCESSOR)
    inputs: dict = {}
    rows = [r for r in plan["rows"] if r.get("family") == FAMILY]
    if not rows:
        raise SystemExit(f"the plan has no {FAMILY} rows")

    for row in rows:
        check_transform(row["transform"])
        key = row["input_key"]
        batch = {
            stem: processor(images=image, return_tensors="pt")["pixel_values"]
            .to(torch.float32)
            .contiguous()
            for stem, image in sources.items()
        }
        if key in inputs:
            for stem, t in batch.items():
                assert torch.equal(t, inputs[key][0][stem]), (row["row"], stem)
        else:
            save(
                pathlib.Path(row["inputs"]),
                {f"input_{s}": t for s, t in batch.items()},
                {"input_key": key, **versions},
            )
            inputs[key] = (batch, {s: sha256(t) for s, t in batch.items()})
            print("inputs", key, {s: tuple(t.shape) for s, t in batch.items()}, row["inputs"])

        model = load_model(row)
        tensors: dict = {}
        map_hw: dict = {}
        found = {}
        worst_agree = 0.0
        for stem, x in batch.items():
            source_hw = sources[stem].size[::-1]
            single = predict(model, x, "cpu", torch.float32)
            depth = predict(model, x, "cpu", torch.float64)
            map_hw[stem] = list(depth.shape[1:])
            tensors.update(summaries(processor, stem, depth, source_hw))

            # The float32 run agrees with the float64 one, on the map and on the source's map.
            peak = float(depth.max())
            agree = max(
                float((single.double() - depth).abs().max()) / peak,
                float(
                    (
                        source_map(processor, single, source_hw).double()
                        - source_map(processor, depth, source_hw)
                    )
                    .abs()
                    .max()
                )
                / peak,
            )
            assert agree < AGREE, (row["row"], stem, agree)
            worst_agree = max(worst_agree, agree)
            found[stem] = (float(depth.mean()), float(depth.min()), peak, agree)

        metadata = {
            "row": row["row"],
            "input_key": key,
            "input_sha256": json.dumps(inputs[key][1], sort_keys=True),
            "input_hw": json.dumps({s: list(t.shape[2:]) for s, t in batch.items()}),
            "photos": json.dumps(
                [
                    {
                        "stem": p["stem"],
                        "sha256": p["sha256"],
                        "source_hw": list(sources[p["stem"]].size[::-1]),
                    }
                    for p in photos
                ]
            ),
            "map_hw": json.dumps(map_hw),
            "pool": str(POOL),
            "grid": str(GRID),
            "f32_agree": f"{worst_agree:.3e}",
            **facts(model),
            **versions,
        }
        path = pathlib.Path(row["fixture"])
        save(path, tensors, metadata)
        print(row["row"], path.name, "f32 agrees", metadata["f32_agree"])
        for stem, (mean, low, high, agree) in found.items():
            print(
                f"   {stem} {map_hw[stem]} mean {mean:.4f}, {low:.4f} to {high:.4f};"
                f" f32 agrees {agree:.2e}"
            )


if __name__ == "__main__":
    main(sys.argv[1])
