"""The Caramel-2 reference runtime, shared by the voxcpm fixture generators.

The reference is Cloudy's `caramel.py` (`naklecha/caramel-2`, MLX), imported by path from a
pinned checkout that is never copied into this repository: the generators take its directory
as `--caramel DIR` (default: the `CARAMEL_PY` environment variable). This module

- checks the pins before anything runs (`check_pins`): `caramel.py`'s sha256 (and the
  checkout's commit, when it is a git checkout), the Python packages it runs on, and, when a
  generator reads the release's weights, their sha256s (`check_weights`);
- imports `caramel.py` (`load_caramel`), optionally behind the f32 shim: `caramel.py`
  hard-codes `mx.bfloat16` (its load casts, the voices, the timestep sinusoid, the AR mask,
  the first patch's condition, the noise), and the shim gives the module a proxy of
  `mlx.core` whose `bfloat16` is `float32`, so the same (bf16-stored) weights run in f32;
- runs the self-checks a fixture is trusted on (`self_check_causal_mask`, and per generator
  the check that its loop calls the release's own compiled step functions);
- writes safetensors files byte for byte reproducibly (`write_safetensors`): header keys and
  metadata sorted, `F32`, `BF16`, `I32` and `F64` tensors, the metadata a map of strings.

Every generator runs with `python -I` in the pinned venv:

    python3.12 -m venv venv
    venv/bin/pip install 'mlx[cpu]==0.32.5' tokenizers==0.22.2 numpy==2.2.6 scipy==1.15.3 \\
        soundfile==0.13.1 pyloudnorm==0.2.0
    git clone https://github.com/naklecha/caramel-2 caramel
    git -C caramel checkout f44268ee688ffb1d857c65905e0e35a5e5dd30f8
    venv/bin/python -I validation/tools/gen_voxcpm_toy_fixtures.py --caramel caramel

The release's weights (`naklecha/caramel-2` @ c9d3330b: `model.safetensors`,
`vocoder.safetensors`, `voices.safetensors`, `config.json`, `tokenizer.json`) are read only
by the real-weight generators, from a directory they are given.
"""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import pathlib
import platform
import struct
import subprocess
import sys
import types
from typing import Mapping, Optional

import numpy as np

CARAMEL_ENV = "CARAMEL_PY"
"""The environment variable naming the `caramel.py` checkout, when `--caramel` is not given."""

CARAMEL_SHA256 = "d9950fcaf615df64dcf381fb87fc3a3ec9d662c6e0141121a87ee43009bae47b"
"""`caramel.py` at `naklecha/caramel-2` f44268e (859 lines)."""

CARAMEL_COMMIT = "f44268ee688ffb1d857c65905e0e35a5e5dd30f8"
"""The checkout's commit, checked when the directory is a git checkout."""

PACKAGES = {
    "mlx": "0.32.5",
    "mlx-cpu": "0.32.5",
    "tokenizers": "0.22.2",
    "numpy": "2.2.6",
    "scipy": "1.15.3",
    "soundfile": "0.13.1",
    "pyloudnorm": "0.2.0",
}
"""The packages `caramel.py` runs on (it imports all of them), at their pinned versions."""

PYTHON = "3.12"
"""The pinned Python minor version."""

WEIGHTS_SHA256 = {
    "model.safetensors": "8b450164f911c252e4bf3c6814acc4baf7c1c77d9c991fa0c129da07a87ff08a",
    "vocoder.safetensors": "ca9f684d651c06ce388a091300afac81675102c10a11b39f4454adc721fe1e73",
    "voices.safetensors": "d7d9b56e15e1a2be6a4200cfae415a86f3c91ef6122a85a1a35ff747dd6f76f1",
}
"""The release's weights, `naklecha/caramel-2` @ c9d3330b."""

DTYPES = ("f32", "bf16")
"""The compute dtypes: `f32` behind the shim, `bf16` as the release runs."""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Adds `--caramel DIR`, the checkout holding `caramel.py`."""
    parser.add_argument(
        "--caramel",
        type=pathlib.Path,
        default=os.environ.get(CARAMEL_ENV),
        help=f"the caramel-2 checkout holding caramel.py (default: ${CARAMEL_ENV})",
    )


def sha256(path: pathlib.Path) -> str:
    """A file's sha256, read in 16 MiB blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def checkout_commit(checkout: pathlib.Path) -> Optional[str]:
    """The checkout's `HEAD`, or None when it is not a git checkout."""
    done = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    return done.stdout.strip() if done.returncode == 0 else None


def check_pins(checkout: Optional[pathlib.Path]) -> dict:
    """Checks every pin, exiting on the first that does not hold; returns them as the
    fixtures' metadata (strings): `caramel_py_sha256`, `caramel_commit`, each package's
    version, `python` and `platform`."""
    if checkout is None:
        sys.exit(f"no caramel.py checkout: pass --caramel DIR or set ${CARAMEL_ENV}")
    source = checkout / "caramel.py"
    if not source.is_file():
        sys.exit(f"{source} is not there")
    got = sha256(source)
    if got != CARAMEL_SHA256:
        sys.exit(f"{source}: sha256 {got}, not the pinned {CARAMEL_SHA256}")
    commit = checkout_commit(checkout)
    if commit is not None and commit != CARAMEL_COMMIT:
        sys.exit(f"{checkout} is at {commit}, not the pinned {CARAMEL_COMMIT}")
    python = ".".join(platform.python_version_tuple()[:2])
    if python != PYTHON:
        sys.exit(f"Python is {python}, not the pinned {PYTHON}")
    pins = {"caramel_py_sha256": CARAMEL_SHA256, "caramel_commit": CARAMEL_COMMIT}
    for name, want in PACKAGES.items():
        got = importlib.metadata.version(name)
        if got != want:
            sys.exit(f"{name} is {got}, not the pinned {want}")
        pins[name] = got
    pins["python"] = platform.python_version()
    pins["platform"] = f"{platform.system()}-{platform.machine()}"
    return pins


def check_weights(weights: pathlib.Path, pins: Mapping[str, str] = WEIGHTS_SHA256) -> dict:
    """Checks a release's safetensors files against their pinned sha256s (`pins`, by file
    name; Caramel-2's three by default, about 2.4 GB read); returns them as metadata
    (`weights.<file>`)."""
    out = {}
    for name, want in pins.items():
        got = sha256(weights / name)
        if got != want:
            sys.exit(f"{weights / name}: sha256 {got}, not the pinned {want}")
        out[f"weights.{name}"] = got
    return out


class F32Mx(types.ModuleType):
    """`mlx.core` with `bfloat16` read as `float32`: the f32 shim. Every other name is
    `mlx.core`'s own."""

    def __init__(self, mx):
        super().__init__("mlx.core.f32_shim")
        self._mx = mx
        self.bfloat16 = mx.float32

    def __getattr__(self, name):
        return getattr(self._mx, name)


def load_caramel(checkout: pathlib.Path, dtype: str) -> types.ModuleType:
    """`caramel.py`, imported by path from the (checked) checkout, on the CPU; behind the f32
    shim when `dtype` is `f32`."""
    if dtype not in DTYPES:
        sys.exit(f"dtype {dtype!r} is not one of {DTYPES}")
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    spec = importlib.util.spec_from_file_location("caramel_reference", checkout / "caramel.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["caramel_reference"] = module
    spec.loader.exec_module(module)
    if dtype == "f32":
        module.mx = F32Mx(mx)
    return module


def assert_engine_dtype(engine, dtype: str) -> None:
    """Every model parameter, vocoder tensor and voice prefix is in `dtype` (the shim
    reached them all, or the release's bf16 stands)."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    want = mx.float32 if dtype == "f32" else mx.bfloat16
    for name, p in tree_flatten(engine.model.parameters()):
        assert p.dtype == want, (name, p.dtype)
    assert engine.model.feat_encoder.special_token.dtype == want
    for voice in engine.voices.values():
        for k in ("bk", "bv", "rk", "rv"):
            assert voice[k].dtype == want, (k, voice[k].dtype)
    assert engine.vocoder.in0_w.dtype == mx.float32


def self_check_causal_mask(caramel, seed: int, heads: int, kv_heads: int, head_dim: int,
                           past: int, length: int) -> dict:
    """MLX's `"causal"` mask, with keys past the queries (a chunk over a cached prefix, as
    `Attention.__call__` runs it), is the explicit bottom-right-aligned additive mask: query
    `i` sees keys `0 ..= past + i`. Also checked: the top-left-aligned mask gives other
    values (the check can fail). Returns the gaps, for the report."""
    mx = caramel.mx
    rng = np.random.default_rng(seed)
    q = mx.array(rng.standard_normal((1, heads, length, head_dim)), dtype=mx.float32)
    k = mx.array(rng.standard_normal((1, kv_heads, past + length, head_dim)), dtype=mx.float32)
    v = mx.array(rng.standard_normal((1, kv_heads, past + length, head_dim)), dtype=mx.float32)
    scale = head_dim ** -0.5

    def explicit(shift: int):
        i = np.arange(length)[:, None]
        j = np.arange(past + length)[None, :]
        mask = np.where(j <= i + shift, 0.0, -np.inf).astype(np.float32)
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mx.array(mask))

    causal = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
    bottom_right = float(mx.max(mx.abs(causal - explicit(past))).item())
    top_left = float(mx.max(mx.abs(causal - explicit(0))).item())
    assert bottom_right <= 1e-6, f"causal vs bottom-right: {bottom_right}"
    assert top_left > 1e-2, f"causal vs top-left: {top_left} (the check does not discriminate)"
    return {"bottom_right_gap": bottom_right, "top_left_gap": top_left}


def to_numpy(x, dtype=np.float32) -> np.ndarray:
    """An MLX array (or anything `np.asarray` takes) as a contiguous numpy array."""
    import mlx.core as mx

    if isinstance(x, mx.array):
        if x.dtype == mx.bfloat16:
            x = x.astype(mx.float32)
        x = np.array(x)
    return np.ascontiguousarray(np.asarray(x, dtype=dtype))


class Bf16:
    """A tensor to write as `BF16`: float32 values rounded to bfloat16 (round to nearest,
    ties to even), kept as their bits; `values` gives them back as float32, exactly."""

    def __init__(self, x):
        x = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
        assert np.all(np.isfinite(x))
        u = x.view(np.uint32).astype(np.uint64)
        self.bits = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
        self.shape = x.shape

    @property
    def values(self) -> np.ndarray:
        return (self.bits.astype(np.uint32) << 16).view(np.float32).reshape(self.shape)


SAFETENSORS_DTYPES = {
    np.dtype(np.float32): "F32",
    np.dtype(np.float64): "F64",
    np.dtype(np.int32): "I32",
    np.dtype(np.int16): "I16",
}


def write_safetensors(path: pathlib.Path, tensors: Mapping[str, object],
                      metadata: Mapping[str, str]) -> None:
    """A safetensors file whose bytes are a function of its contents: the tensors (numpy
    float32, float64, int32 or int16 arrays, or `Bf16`) in name order, the header's keys sorted
    and padded to 8 bytes, `__metadata__` (strings) sorted. Makes its directory."""
    header = {"__metadata__": {k: str(metadata[k]) for k in sorted(metadata)}}
    blobs, offset = [], 0
    for name in sorted(tensors):
        t = tensors[name]
        if isinstance(t, Bf16):
            dtype, blob, shape = "BF16", t.bits.astype("<u2").tobytes(), t.shape
        else:
            t = np.ascontiguousarray(t)
            dtype = SAFETENSORS_DTYPES[t.dtype]
            blob, shape = t.astype(t.dtype.newbyteorder("<")).tobytes(), t.shape
        header[name] = {
            "dtype": dtype,
            "shape": [int(d) for d in shape],
            "data_offsets": [offset, offset + len(blob)],
        }
        blobs.append(blob)
        offset += len(blob)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


def write_json(path: pathlib.Path, value) -> None:
    """`value` as JSON, indented by 2, with a trailing newline (the release's `config.json`
    form)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")
