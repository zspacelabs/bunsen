# SPDX-License-Identifier: AGPL-3.0-only
"""The shared steps of the `ultralytics` fixture generators.

This module imports the `ultralytics` package (AGPL-3.0), so it is AGPL-3.0 itself, and sits in
`validation/tools/agpl/` beside that licence. Only the scripts beside it import it: nothing outside
`agpl/` does, and the non-AGPL helpers in `validation/tools/` never import it (it may import them).

The photo generators (`gen_ultralytics_{det,sem,depth}_fixtures.py`) read their plan through
`PhotoPlan`: the committed photos checked and read as the package's predictor reads a file, each
row's inputs built by the package's own predictor and written once per input key, and each
fixture written with the metadata every photo fixture carries. Each generator keeps its own
tensors, cross-checks and constants.

`load_net` loads a release file's pickled model in float64; `norm_facts` and `class_names` are
the release file's facts its tensors don't carry, which every Ultralytics fixture records.
`norm_names` is the batch norms' parameter names the toy generators initialize.

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

    from ultralytics_plan import PhotoPlan, check_transform, load_net, norm_facts

    plan = PhotoPlan(plan_path)
    for row in plan.rows:
        check_transform(row["transform"], STATED, "depth")
        model, predictor, batch = plan.reference_inputs(row)
        checkpoint, net = load_net(row)
        tensors = ...
        metadata = {**plan.metadata(row, batch, checkpoint, args), **norm_facts(net)}
        plan.save_fixture(row, tensors, metadata)

Run the generators with `python -I` from the repository root; each puts its own directory on the
path itself.
"""

import hashlib
import json
import pathlib
from typing import Optional

import cv2
import torch
import ultralytics
from safetensors.torch import save_file
from ultralytics import YOLO
from ultralytics.utils.patches import imread


def sha256(t: torch.Tensor) -> str:
    """The SHA-256 of a CPU tensor's bytes."""
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def check_transform(t: dict, stated: dict, what: str, pad_fill: Optional[float] = None) -> None:
    """Refuses a plan transform other than the one bunsen states for the package's `what`
    predictor: `stated`'s fields, and each channel padded with `pad_fill`, or, without one, no
    padding at all."""
    given = {k: t.get(k) for k in stated}
    if pad_fill is None:
        padding = not t.get("pad_fill") and not t.get("pad_multiple")
    else:
        fill = t.get("pad_fill") or []
        padding = len(fill) == 3 and not any(abs(v - pad_fill) > 1e-7 for v in fill)
    if given != stated or not padding:
        raise SystemExit(f"not the package's {what} transform: {t}")


def load_net(row: dict) -> tuple:
    """The row's release file and its pickled model, in float64 and in eval mode."""
    # The release file is a pickled module: it needs the full unpickler. The files are the
    # release's own, pinned by digest in the catalog and checked by bunsen's cache.
    checkpoint = torch.load(row["checkpoint"], map_location="cpu", weights_only=False)
    return checkpoint, checkpoint["model"].to(torch.float64).eval()


def norm_facts(net: torch.nn.Module) -> dict:
    """The release file's batch norms' epsilons and its activations' kinds, each as the sorted
    set of what the model holds."""
    eps = sorted({m.eps for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)})
    acts = sorted(
        {
            type(m.act).__name__
            for m in net.modules()
            if isinstance(getattr(m, "act", None), torch.nn.Module)
        }
    )
    return {"norm_eps": json.dumps(eps), "acts": json.dumps(acts)}


def class_names(net: torch.nn.Module) -> str:
    """The release file's class names, in class order, as JSON."""
    names = net.names
    return json.dumps([names[i] for i in range(len(names))])


def norm_names(model: torch.nn.Module) -> set:
    """The parameter names of the model's batch norms."""
    names = set()
    for prefix, module in model.named_modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            names.update(f"{prefix}.{name}" for name, _ in module.named_parameters())
    return names


class PhotoPlan:
    """A photo generator's plan, as a `*-fixture-plan` binary writes it: its rows and the
    committed photos, each checked against its digest and read as the package's predictor reads
    a file (`imread`, BGR), with the inputs written so far, per input key."""

    def __init__(self, plan_path: str):
        self.plan = json.loads(pathlib.Path(plan_path).read_text())
        self.photos = self.plan["images"]
        for photo in self.photos:
            data = pathlib.Path(photo["path"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != photo["sha256"]:
                raise SystemExit(f"{photo['path']}: not the committed photo")
        self.sources = {p["stem"]: imread(p["path"]) for p in self.photos}
        self.versions = {
            "ultralytics": ultralytics.__version__,
            "torch": torch.__version__,
            "opencv": cv2.__version__,
        }
        # Each input key's inputs and their digests, as its first row built them.
        self.inputs: dict = {}

    @property
    def rows(self) -> list:
        """The plan's rows."""
        return self.plan["rows"]

    def reference_inputs(self, row: dict) -> tuple:
        """The row's model, its predictor and its inputs (`{photo: [1, 3, h, w]}` float32): the
        package's own predictor at its defaults, set up by a prediction on the first photo,
        preprocesses each photo. The first row of an input key writes the inputs to its `inputs`
        path; every later row's must equal them."""
        model = YOLO(row["checkpoint"])
        model.predict(self.sources[self.photos[0]["stem"]], verbose=False)
        predictor = model.predictor
        batch = {
            stem: predictor.preprocess([bgr]).to(torch.float32).cpu().contiguous()
            for stem, bgr in self.sources.items()
        }
        key = row["input_key"]
        if key in self.inputs:
            for stem, t in batch.items():
                assert torch.equal(t, self.inputs[key][0][stem]), (row["row"], stem)
        else:
            path = pathlib.Path(row["inputs"])
            path.parent.mkdir(parents=True, exist_ok=True)
            save_file(
                {f"input_{s}": t for s, t in batch.items()},
                str(path),
                metadata={"input_key": key, **self.versions},
            )
            self.inputs[key] = (batch, {s: sha256(t) for s, t in batch.items()})
            print("inputs", key, {s: tuple(t.shape) for s, t in batch.items()}, path)
        return model, predictor, batch

    def metadata(self, row: dict, batch: dict, checkpoint: dict, args: dict) -> dict:
        """The metadata every photo fixture carries: the row, the input key, each input's SHA-256
        (of its float32 bytes) and size, the photos' files and sizes, the predictor's arguments,
        the version that saved the release file, and the versions."""
        key = row["input_key"]
        return {
            "row": row["row"],
            "input_key": key,
            "input_sha256": json.dumps(self.inputs[key][1], sort_keys=True),
            "input_hw": json.dumps({s: list(t.shape[2:]) for s, t in batch.items()}),
            "photos": json.dumps(
                [
                    {
                        "stem": p["stem"],
                        "sha256": p["sha256"],
                        "source_hw": list(self.sources[p["stem"]].shape[:2]),
                    }
                    for p in self.photos
                ]
            ),
            "predictor": json.dumps(args),
            "saved_by": str(checkpoint.get("version")),
            **self.versions,
        }

    @staticmethod
    def save_fixture(row: dict, tensors: dict, metadata: dict) -> pathlib.Path:
        """Writes the row's fixture to its `fixture` path, its floating tensors as float32 and
        its integer tensors as they are; returns the path."""
        tensors = {
            k: (v.to(torch.float32) if v.is_floating_point() else v).contiguous()
            for k, v in tensors.items()
        }
        path = pathlib.Path(row["fixture"])
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(path), metadata=metadata)
        return path
