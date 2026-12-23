#!/usr/bin/env python3
"""Generate the VoxCPM PyTorch cross-check fixtures: OpenBMB's `voxcpm` modules on Caramel-2.

Caramel-2 is VoxCPM2 distilled: the same four MiniCPM-4 stacks, local encoder, local
diffusion transformer and projections, under VoxCPM2's own tensor names. This generator builds
those parts from OpenBMB's PyTorch package (`OpenBMB/VoxCPM` @ 300e4260, Apache-2.0), imported
by path from a pinned checkout that is never copied into this repository, in a VoxCPM2 config
shrunk to Caramel's geometry, loads the release's `model.safetensors` into them (every tensor
consumed, none missing: `load_state_dict(strict=True)`), and runs them in float32 on the CPU
on the inputs caramel.py's float32 fixtures were made from
(`caramel-2.reference.safetensors`, `gen_caramel2_fixtures.py`). bunsen is then held to two
independent references on the same inputs, and the two references to each other (the gaps
in the output's metadata `vs_caramel`).

Run once; commit the output. Regenerating is not part of CI. The runtime is its own venv
(PyTorch, not MLX), Python 3.12, from PyPI's index (PyPI's Linux `torch` wheel is a CUDA
build, `2.15.0+cu132`; the run hides the devices and refuses to start if one is visible, so
every kernel is the CPU's):

    uv venv --python 3.12 torch-venv
    uv pip install --python torch-venv/bin/python torch==2.15.0 numpy==2.2.6 \\
        pydantic==2.14.4 einops==0.8.2 safetensors==0.8.0
    git clone https://github.com/OpenBMB/VoxCPM voxcpm
    git -C voxcpm checkout 300e4260b509066151d623dc9c0aa922cf82232b
    CUDA_VISIBLE_DEVICES= torch-venv/bin/python -I \\
        validation/tools/gen_voxcpm_torch_fixtures.py --voxcpm voxcpm \\
        --voxcpm-config VOXCPM2_CONFIG --weights WEIGHTS_DIR

`--voxcpm` is the checkout (its `src/voxcpm/modules` is imported); `--voxcpm-config` is
VoxCPM2's `config.json` (`openbmb/VoxCPM2`, sha256 405f0dcd...); `--weights` holds the
release's files (`naklecha/caramel-2` @ c9d3330b). Only `voxcpm.modules` is imported, as a
package whose parent `voxcpm/__init__.py` is not run (it pulls the whole application in):
`minicpm4`, `locenc`, `locdit`, `layers`, which need torch, pydantic and einops alone. The
modules are put together as `VoxCPM2Model.__init__` (`model/voxcpm2.py`) puts them, less
the tokenizer and the AudioVAE (Caramel ships its own vocoder; the torch side does not run
it): VoxCPM2's `lm_config` with `num_hidden_layers` 14 and `intermediate_size` 3072, and
`residual_lm_num_layers` 4 (every other field is checked equal to Caramel's `config.json`).

Expected wall time: under a minute on one CPU thread; measured on an x86_64 machine at 20 s
(the pins and the load 9 s, the prefills 4 s, the solves 6 s), peak RSS 7.1 GB. One thread
(`torch.set_num_threads(1)`), so the float32 sums run in one order: two runs wrote the same
bytes.

What runs, all float32 (`[c2p_torch_checks]`, scratch/caramel2/PLAN.md §4.3):

- the prefill, per take of the reference file: the voice's stored key/value prefix put into
  each language model's `StaticKVCache` with its own `fill_caches`, then the take's ids
  through `MiniCPMModel.forward_step` a position at a time from the voice's length (the
  cache's `step()`), the base model's normed outputs fed to the residual model as
  `fusion_concat_proj([h, 0])`, as VoxCPM2's `_inference` does over text positions;
  `forward` (positions from 0, no past) cannot take a prefix;
- `VoxCPMLocEnc` on the reference's fixed patches;
- `VoxCPMLocDiT.forward` (v2) at the reference's evaluated steps 1, 8 and 15 of 16, from the
  reference's solve state there, the conditional and unconditional rows batched as
  `UnifiedCFM.solve_euler` batches them (zero `mu`, the same condition, `dt` zero); the time
  of step `j` is the one voxcpm's own solve passes there (recorded from the `flat125` solve);
- `UnifiedCFM.forward` at `cfg_value` 1.25 (Caramel's `flat125`), 16 and 7 steps,
  `sway_sampling_coef` 1, CFG-Zero*, from the reference's noise (handed to its
  `torch.randn` call, `temperature` 1), `mu` and condition: the state after each evaluated
  step (the estimator's inputs, recorded, then the result).

Outputs, under `validation/models/tts-model-validation/testdata/voxcpm/voxcpm/`:

`caramel-2.torch.safetensors`
    The inputs, copied bitwise from the reference file under its own names (`{take}.ids`,
    `local_encoder.input`, `flow.mu`, `flow.cond`, `flow.noise`, `velocity.j`,
    `velocity.x`), and the outputs, under the reference file's names where it has the same
    quantity:
    - `{take}.prefill.base_hidden`, `{take}.prefill.residual_hidden`: summaries of
      `[1, n, 2048]` over the text positions (`base_hidden` normed), as the reference file
      keeps them (`.sums`, `.sample`, `.stride`, `.shape`);
    - `{take}.steps.lm_h`, `{take}.steps.res_h` `[1, 2048]`: the last position's;
    - `local_encoder.output` `[1, 3, 1024]`;
    - `velocity.t` (F32 `[3]`), `velocity.out` `[3, 2, 4, 64]` (conditional, then
      unconditional);
    - `flat125_16.trajectory` `[15, 1, 4, 64]`, `flat125_7.trajectory` `[6, 1, 4, 64]`,
      `flat125_16.t`, `flat125_7.t` (F32 `[15]`, `[6]`: the time voxcpm's solve passes
      its estimator at each evaluated step, `t_span[0]` less the intervals so far).
    Metadata: the pins (`torch`, `numpy`, `pydantic`, `einops`, `safetensors`, `python`,
    `platform`, `voxcpm_commit`, `voxcpm_config_sha256`, `voxcpm_files` (JSON, each module
    file's sha256), the weights' sha256s as the reference's `weights.<file>`), `generator`,
    `row`, `compute` (`f32`), `device` (`cpu`), `threads`, `inputs_from` and
    `inputs_sha256` (the reference file read), `takes` (the reference's, verbatim),
    `config_overrides` (JSON), `vs_caramel` (JSON: torch against caramel.py's float32 on
    the same inputs, each check's largest gap relative to the reference's largest
    magnitude, the prefill sums relative to their absolute sums).

Output sha256 of the committed file (the generator prints it):

    c6d1850f19b15454aa41b2478113e28e38a46f3995ed25c07e9870dd977a2278  caramel-2.torch.safetensors
"""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import pathlib
import platform
import subprocess
import sys
import time
import types

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import caramel_ref  # noqa: E402
from gen_caramel2_fixtures import summary  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "validation/models/tts-model-validation/testdata/voxcpm/voxcpm"

ROWS = {"caramel-2": "naklecha/caramel-2 @ c9d3330b"}
"""The rows the generator writes fixtures for, with their weights' source."""

REFERENCE = "caramel-2.reference.safetensors"
"""caramel.py's float32 fixtures, whose inputs the torch side runs on."""

REFERENCE_SHA256 = "bc19bf10df899fbc7a208e4cca92a616e74c4073f7c4a38a057d3f34f2d47312"
"""The committed `REFERENCE` (`gen_caramel2_fixtures.py`'s output)."""

VOXCPM_COMMIT = "300e4260b509066151d623dc9c0aa922cf82232b"
"""`OpenBMB/VoxCPM`'s commit, checked when the checkout is a git checkout."""

VOXCPM_FILES = {
    "src/voxcpm/modules/__init__.py":
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "src/voxcpm/modules/minicpm4/__init__.py":
        "c2d6c1a428844a709d88e0312f07a79f337b4cfd58334756013786510e399f11",
    "src/voxcpm/modules/minicpm4/config.py":
        "5bed3ea87242f0ad5d0e8d80d602eea4373c9d175e26f5bb324b3c93ad7db36d",
    "src/voxcpm/modules/minicpm4/cache.py":
        "644acd3bf7cf8313f2ba285f68c41967fcedb57e5f5d8f38a883acc385ee030d",
    "src/voxcpm/modules/minicpm4/model.py":
        "0733349295d13b2ec57e979058fa64becec821b9bd475e188eb4033fc016d2d2",
    "src/voxcpm/modules/locenc/__init__.py":
        "257ee6d2ee516f7065573180c7c2b175b06e7c59b8b89998b34b6ffafd7bb332",
    "src/voxcpm/modules/locenc/local_encoder.py":
        "ab1d3c5b4028573495e2bc57d548af0310a577cee04c57055aaafcf94a1e1729",
    "src/voxcpm/modules/locdit/__init__.py":
        "a22d80973102835a5edcca027e59cefc611a6d2afec1af98690727bcfc4b3685",
    "src/voxcpm/modules/locdit/local_dit.py":
        "d6e82cee3f5157724b1c998325163c96fe1fff5f11a733c89faacafe9987223b",
    "src/voxcpm/modules/locdit/local_dit_v2.py":
        "7ea51eb5acc8475ffa41649852ee8d5d3f2a601b962f313f9e1c7eb109542b2f",
    "src/voxcpm/modules/locdit/unified_cfm.py":
        "e4535337024cf44b6888eccfd39ccbe98684e302dd1836e05f940b4d626dcfdf",
    "src/voxcpm/modules/layers/__init__.py":
        "4578ed00894dce44a30e2cb153f9ade69382391a0530d718a52634a1beb43c1a",
    "src/voxcpm/modules/layers/scalar_quantization_layer.py":
        "3e8c661a0eae8ecbf5abbebbea8971a962e95ebef8ea887b5ca4796d9436ca9d",
}
"""The checkout's files the generator imports, at their sha256s."""

VOXCPM_CONFIG_SHA256 = "405f0dcd92f7feba6011ed4eac5c8d4f74cba9712f07fd5cfa3063bbdd95402c"
"""VoxCPM2's `config.json` (`openbmb/VoxCPM2`)."""

PACKAGES = {
    "torch": "2.15.0",
    "numpy": "2.2.6",
    "pydantic": "2.14.4",
    "einops": "0.8.2",
    "safetensors": "0.8.0",
}
"""The packages the generator and voxcpm's modules run on, at their pinned versions."""

PYTHON = "3.12"
"""The pinned Python minor version."""

CONFIG_OVERRIDES = {
    "lm_config.num_hidden_layers": 14,
    "lm_config.intermediate_size": 3072,
    "residual_lm_num_layers": 4,
}
"""VoxCPM2's config shrunk to Caramel-2's geometry (PLAN.md §4.3)."""

TAKES = ("take_a", "take_b")
"""The reference file's takes, each prefilled."""

FLOW_STEPS = (16, 7)
"""The `flat125` solves' step counts."""

FLAT125 = 1.25
"""Caramel's `flat125` schedule: voxcpm's loop at a constant `cfg_value`."""

INPUTS = ("local_encoder.input", "flow.mu", "flow.cond", "flow.noise", "velocity.j",
          "velocity.x")
"""The reference file's inputs the torch side runs on, copied into the output."""

THREADS = 1
"""Torch's CPU threads."""


def check_pins(checkout: pathlib.Path, config: pathlib.Path) -> dict:
    """Checks every pin, exiting on the first that does not hold; returns them as the
    fixture's metadata (strings)."""
    python = ".".join(platform.python_version_tuple()[:2])
    if python != PYTHON:
        sys.exit(f"Python is {python}, not the pinned {PYTHON}")
    pins = {}
    for name, want in PACKAGES.items():
        got = importlib.metadata.version(name)
        if got.split("+")[0] != want:
            sys.exit(f"{name} is {got}, not the pinned {want}")
        pins[name] = got
    pins["python"] = platform.python_version()
    pins["platform"] = f"{platform.system()}-{platform.machine()}"
    done = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"],
                          capture_output=True, text=True)
    if done.returncode == 0 and done.stdout.strip() != VOXCPM_COMMIT:
        sys.exit(f"{checkout} is at {done.stdout.strip()}, not the pinned {VOXCPM_COMMIT}")
    pins["voxcpm_commit"] = VOXCPM_COMMIT
    for rel, want in VOXCPM_FILES.items():
        got = caramel_ref.sha256(checkout / rel)
        if got != want:
            sys.exit(f"{checkout / rel}: sha256 {got}, not the pinned {want}")
    pins["voxcpm_files"] = json.dumps(VOXCPM_FILES, sort_keys=True)
    got = caramel_ref.sha256(config)
    if got != VOXCPM_CONFIG_SHA256:
        sys.exit(f"{config}: sha256 {got}, not the pinned {VOXCPM_CONFIG_SHA256}")
    pins["voxcpm_config_sha256"] = got
    return pins


def import_voxcpm_modules(checkout: pathlib.Path) -> types.ModuleType:
    """`voxcpm.modules` from the checkout, under a `voxcpm` package whose `__init__.py` is
    not run (it imports the whole application); returns `voxcpm.modules`."""
    package = types.ModuleType("voxcpm")
    package.__path__ = [str(checkout / "src/voxcpm")]
    sys.modules["voxcpm"] = package
    spec = importlib.util.spec_from_file_location(
        "voxcpm.modules", checkout / "src/voxcpm/modules/__init__.py",
        submodule_search_locations=[str(checkout / "src/voxcpm/modules")])
    modules = importlib.util.module_from_spec(spec)
    sys.modules["voxcpm.modules"] = modules
    spec.loader.exec_module(modules)
    for name in ("minicpm4", "locenc", "locdit", "layers"):
        importlib.import_module(f"voxcpm.modules.{name}")
    return modules


def shrunk_config(voxcpm2: dict, caramel: dict) -> dict:
    """VoxCPM2's config with `CONFIG_OVERRIDES`; every field Caramel's `config.json` also
    states is checked equal to it."""
    cfg = json.loads(json.dumps(voxcpm2))
    lm = cfg["lm_config"]
    lm["num_hidden_layers"] = CONFIG_OVERRIDES["lm_config.num_hidden_layers"]
    lm["intermediate_size"] = CONFIG_OVERRIDES["lm_config.intermediate_size"]
    cfg["residual_lm_num_layers"] = CONFIG_OVERRIDES["residual_lm_num_layers"]
    b = caramel["backbone"]
    rope = lm["rope_scaling"]
    pairs = {
        "vocab_size": (lm["vocab_size"], b["vocab_size"]),
        "hidden_size": (lm["hidden_size"], b["hidden_size"]),
        "intermediate_size": (lm["intermediate_size"], b["intermediate_size"]),
        "num_layers": (lm["num_hidden_layers"], b["num_layers"]),
        "num_heads": (lm["num_attention_heads"], b["num_heads"]),
        "num_kv_heads": (lm["num_key_value_heads"], b["num_kv_heads"]),
        "head_dim": (lm["kv_channels"], b["head_dim"]),
        "rms_eps": (lm["rms_norm_eps"], b["rms_eps"]),
        "rope_theta": (lm["rope_theta"], b["rope_theta"]),
        "max_pos": (lm["max_position_embeddings"], b["max_pos"]),
        "rope_orig_max_pos": (rope["original_max_position_embeddings"],
                              b["rope_orig_max_pos"]),
        "rope_short_factor": (rope["short_factor"], b["rope_short_factor"]),
        "rope_long_factor": (rope["long_factor"], b["rope_long_factor"]),
        "residual_layers": (cfg["residual_lm_num_layers"], b["residual_layers"]),
        "residual_no_rope": (cfg["residual_lm_no_rope"], b["residual_no_rope"]),
        "use_mup": (lm["use_mup"], False),
        "fsq_dim": (cfg["scalar_quantization_latent_dim"], caramel["fsq_dim"]),
        "fsq_scale": (cfg["scalar_quantization_scale"], caramel["fsq_scale"]),
        "patch_size": (cfg["patch_size"], caramel["patch_size"]),
        "feat_dim": (cfg["feat_dim"], caramel["feat_dim"]),
        "max_length": (cfg["max_length"], caramel["max_length"]),
    }
    for part, theirs in (("encoder_config", caramel["encoder"]),
                         ("dit_config", caramel["flow"])):
        ours = cfg[part]
        pairs[f"{part}.hidden"] = (ours["hidden_dim"], theirs["hidden_size"])
        pairs[f"{part}.ffn"] = (ours["ffn_dim"], theirs["intermediate_size"])
        pairs[f"{part}.heads"] = (ours["num_heads"], theirs["num_heads"])
        pairs[f"{part}.layers"] = (ours["num_layers"], theirs["num_layers"])
        pairs[f"{part}.head_dim"] = (ours["kv_channels"], theirs["head_dim"])
    for name, (ours, theirs) in pairs.items():
        assert ours == theirs, f"{name}: VoxCPM2's (shrunk) {ours} vs Caramel's {theirs}"
    assert cfg["dit_config"]["mean_mode"] is False
    return cfg


def build_model(modules, cfg: dict):
    """The parts of `VoxCPM2Model` the checkpoint holds, built from voxcpm's modules as its
    `__init__` builds them (`model/voxcpm2.py`), under its attribute names."""
    import torch.nn as nn

    MiniCPM4Config = modules.minicpm4.MiniCPM4Config
    MiniCPMModel = modules.minicpm4.MiniCPMModel
    lm_config = MiniCPM4Config(**cfg["lm_config"])
    h = lm_config.hidden_size
    enc, dit = cfg["encoder_config"], cfg["dit_config"]

    def local(part: dict):
        c = lm_config.model_copy(deep=True)
        c.hidden_size = part["hidden_dim"]
        c.intermediate_size = part["ffn_dim"]
        c.num_attention_heads = part["num_heads"]
        c.num_hidden_layers = part["num_layers"]
        c.kv_channels = part["kv_channels"]
        c.vocab_size = 0
        return c

    m = nn.Module()
    m.base_lm = MiniCPMModel(lm_config)
    residual = lm_config.model_copy(deep=True)
    residual.num_hidden_layers = cfg["residual_lm_num_layers"]
    residual.vocab_size = 0
    residual.no_rope = cfg["residual_lm_no_rope"]
    m.residual_lm = MiniCPMModel(residual)
    m.feat_encoder = modules.locenc.VoxCPMLocEnc(local(enc), input_dim=cfg["feat_dim"])
    cfm = modules.locdit.CfmConfig(**{k: v for k, v in dit["cfm_config"].items()})
    m.feat_decoder = modules.locdit.UnifiedCFM(
        in_channels=cfg["feat_dim"], cfm_params=cfm,
        estimator=modules.locdit.VoxCPMLocDiTV2(local(dit), in_channels=cfg["feat_dim"]),
        mean_mode=dit["mean_mode"])
    m.fsq_layer = modules.layers.ScalarQuantizationLayer(
        h, h, cfg["scalar_quantization_latent_dim"], cfg["scalar_quantization_scale"])
    m.enc_to_lm_proj = nn.Linear(enc["hidden_dim"], h)
    m.lm_to_dit_proj = nn.Linear(h, dit["hidden_dim"])
    m.res_to_dit_proj = nn.Linear(h, dit["hidden_dim"])
    m.fusion_concat_proj = nn.Linear(2 * h, h)
    m.stop_proj = nn.Linear(h, h)
    m.stop_actn = nn.SiLU()
    m.stop_head = nn.Linear(h, 2, bias=False)
    return m


def load_weights(m, weights: pathlib.Path) -> int:
    """The release's `model.safetensors` into `m`, every tensor consumed and every
    parameter set (`strict`); returns the tensors loaded."""
    import torch
    from safetensors.torch import load_file

    state = load_file(str(weights / "model.safetensors"))
    m.load_state_dict(state, strict=True)
    for name, p in m.state_dict().items():
        assert p.dtype == torch.float32, (name, p.dtype)
    return len(state)


def read_reference(path: pathlib.Path) -> tuple:
    """The reference file's tensors (numpy) and metadata."""
    from safetensors import safe_open

    tensors, meta = {}, {}
    with safe_open(str(path), framework="np") as f:
        meta = f.metadata()
        for k in f.keys():
            tensors[k] = f.get_tensor(k)
    return tensors, meta


def prefill(m, voices, voice: str, ids: np.ndarray, cache_len: int) -> tuple:
    """The take's ids over the voice's stored prefix: each language model's cache filled
    with `fill_caches`, then `forward_step` a position at a time; the base model's normed
    outputs and the residual model's, `[1, n, 2048]` each."""
    import torch

    def prefix(k: str, v: str):
        bk, bv = voices[f"{voice}.{k}"].float(), voices[f"{voice}.{v}"].float()
        return [(bk[i], bv[i]) for i in range(bk.shape[0])]

    for lm, (k, v) in ((m.base_lm, ("bk", "bv")), (m.residual_lm, ("rk", "rv"))):
        lm.setup_cache(1, cache_len, "cpu", torch.float32)
        lm.kv_cache.fill_caches(prefix(k, v))
    base, residual = [], []
    for token in ids:
        emb = m.base_lm.embed_tokens(torch.tensor([int(token)]))
        pos = torch.tensor([m.base_lm.kv_cache.step()])
        h = m.base_lm.forward_step(emb, pos).clone()
        r_in = m.fusion_concat_proj(torch.cat([h, torch.zeros_like(h)], dim=-1))
        r_pos = torch.tensor([m.residual_lm.kv_cache.step()])
        assert int(r_pos) == int(pos)
        r = m.residual_lm.forward_step(r_in, r_pos).clone()
        base.append(h)
        residual.append(r)
    return torch.stack(base, dim=1), torch.stack(residual, dim=1)


def recording(estimator):
    """The flow's estimator, wrapped in a module that keeps each call's inputs (`calls`)."""
    import torch.nn as nn

    class Recording(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = estimator
            self.calls = []

        def forward(self, x, mu, t, cond, dt):
            self.calls.append(dict(x=x.clone(), t=t.clone()))
            return self.inner(x, mu, t, cond, dt)

    return Recording()


def flat125_solve(m, noise: np.ndarray, mu: np.ndarray, cond: np.ndarray, steps: int):
    """`UnifiedCFM.forward` at `cfg_value` 1.25 from the given noise (`[1, 4, 64]`, handed
    to its `torch.randn`), `mu` (`[1, 2, 1024]`) and condition (`[1, 4, 64]`); returns the
    state after each evaluated step (`[k, 1, 4, 64]`), the time it passed the estimator at
    each, and the estimator's calls."""
    import torch

    cfm = m.feat_decoder
    z = torch.from_numpy(noise).transpose(1, 2).contiguous()
    drawn = []
    real_randn = torch.randn

    def randn(shape, device=None, dtype=None):
        assert tuple(shape) == tuple(z.shape) and dtype == torch.float32, (shape, dtype)
        drawn.append(shape)
        return z.clone()

    estimator = cfm.estimator
    recorder = recording(estimator)
    cfm.estimator = recorder
    torch.randn = randn
    try:
        out = cfm(mu=torch.from_numpy(mu).reshape(1, -1), n_timesteps=steps, patch_size=4,
                  cond=torch.from_numpy(cond).transpose(1, 2).contiguous(), temperature=1.0,
                  cfg_value=FLAT125, sway_sampling_coef=1.0, use_cfg_zero_star=True)
    finally:
        torch.randn = real_randn
        cfm.estimator = estimator
    assert len(drawn) == 1
    states = [c["x"][:1] for c in recorder.calls[1:]] + [out]
    trajectory = torch.stack([s.transpose(1, 2) for s in states]).numpy()
    times = torch.stack([c["t"][0] for c in recorder.calls]).numpy()
    return trajectory, times, recorder.calls


def velocity(m, x: np.ndarray, mu: np.ndarray, t, cond: np.ndarray) -> np.ndarray:
    """The estimator's conditional and unconditional rows (`[2, 4, 64]`) for state `x`
    (`[1, 4, 64]`) at time `t`, batched as `UnifiedCFM.solve_euler` batches them."""
    import torch

    xt = torch.from_numpy(x).transpose(1, 2).contiguous()
    c = torch.from_numpy(cond).transpose(1, 2).contiguous()
    mu_in = torch.zeros([2, 2048])
    mu_in[:1] = torch.from_numpy(mu).reshape(1, -1)
    t_in = t.reshape(1).repeat(2)
    out = m.feat_decoder.estimator(torch.cat([xt, xt]), mu_in, t_in, torch.cat([c, c]),
                                   torch.zeros(2))
    return out.transpose(1, 2).numpy()


def relative_gap(actual: np.ndarray, expected: np.ndarray) -> float:
    a = np.asarray(actual, dtype=np.float64).reshape(-1)
    e = np.asarray(expected, dtype=np.float64).reshape(-1)
    assert a.shape == e.shape, (a.shape, e.shape)
    scale = np.max(np.abs(e))
    return float(np.max(np.abs(a - e)) / (scale if scale > 0 else 1.0))


def summary_gaps(x: np.ndarray, ref: dict, name: str) -> tuple:
    """`x` against the reference's summary `name`: the sample's relative gap, the sums'."""
    flat = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    assert list(ref[f"{name}.shape"]) == list(x.shape), name
    stride = int(ref[f"{name}.stride"][0])
    sample = relative_gap(flat[::stride], ref[f"{name}.sample"])
    wide = flat.astype(np.float64)
    got = [wide.sum(), np.abs(wide).sum(), (wide * wide).sum()]
    want = ref[f"{name}.sums"]
    sums = max(abs(got[0] - want[0]) / want[1], abs(got[1] - want[1]) / want[1],
               abs(got[2] - want[2]) / want[2])
    return sample, float(sums)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--voxcpm", type=pathlib.Path, required=True,
                        help="the OpenBMB/VoxCPM checkout")
    parser.add_argument("--voxcpm-config", type=pathlib.Path, required=True,
                        help="VoxCPM2's config.json")
    parser.add_argument("--weights", type=pathlib.Path, required=True,
                        help="the release's files (config, model, voices)")
    parser.add_argument("--row", choices=sorted(ROWS), default="caramel-2",
                        help="the row the fixtures are for")
    args = parser.parse_args()
    t0 = time.time()
    pins = check_pins(args.voxcpm, args.voxcpm_config)
    pins.update(caramel_ref.check_weights(args.weights))
    reference_path = OUT / REFERENCE
    got = caramel_ref.sha256(reference_path)
    if got != REFERENCE_SHA256:
        sys.exit(f"{reference_path}: sha256 {got}, not the pinned {REFERENCE_SHA256}")

    import torch
    from safetensors.torch import load_file

    if torch.cuda.is_available():
        sys.exit("CUDA is visible: run with CUDA_VISIBLE_DEVICES= (the fixtures are the CPU's)")
    torch.set_num_threads(THREADS)
    torch.set_float32_matmul_precision("highest")
    torch.set_grad_enabled(False)

    modules = import_voxcpm_modules(args.voxcpm)
    cfg = shrunk_config(json.loads(args.voxcpm_config.read_text()),
                        json.loads((args.weights / "config.json").read_text()))
    m = build_model(modules, cfg).float().eval()
    loaded = load_weights(m, args.weights)
    voices = load_file(str(args.weights / "voices.safetensors"))
    ref, ref_meta = read_reference(reference_path)
    takes = json.loads(ref_meta["takes"])
    for pin in caramel_ref.WEIGHTS_SHA256:
        assert ref_meta[f"weights.{pin}"] == pins[f"weights.{pin}"], pin
    print(f"loaded {loaded} tensors in {time.time() - t0:.0f} s", flush=True)

    io = {k: ref[k] for k in INPUTS}
    vs = {}
    for take in TAKES:
        facts = takes[take]
        ids = ref[f"{take}.ids"]
        io[f"{take}.ids"] = ids
        assert facts["voice_prefix_len"] + len(ids) == facts["prefix_len"], take
        base, residual = prefill(m, voices, facts["voice"], ids, facts["cache_len"])
        for name, x in (("base_hidden", base), ("residual_hidden", residual)):
            x = x.numpy()
            key = f"{take}.prefill.{name}"
            summary(io, key, x, "f32")
            sample, sums = summary_gaps(x, ref, key)
            vs[f"{key}.sample"] = sample
            vs[f"{key}.sums"] = sums
        for key, x in (("lm_h", base), ("res_h", residual)):
            last = np.ascontiguousarray(x[:, -1, :].numpy())
            io[f"{take}.steps.{key}"] = last
            vs[f"{take}.steps.{key}"] = relative_gap(last[0], ref[f"{take}.steps.{key}"][0])
        print(f"  {take} prefilled ({len(ids)} ids), {time.time() - t0:.0f} s", flush=True)

    x = torch.from_numpy(ref["local_encoder.input"])
    out = m.feat_encoder(x).numpy()
    io["local_encoder.output"] = np.ascontiguousarray(out)
    vs["local_encoder.output"] = relative_gap(out, ref["local_encoder.output"])

    calls16 = None
    for steps in FLOW_STEPS:
        trajectory, times, calls = flat125_solve(m, ref["flow.noise"], ref["flow.mu"],
                                                  ref["flow.cond"], steps)
        zero = max(1, int((steps + 1) * 0.04))
        assert trajectory.shape == (steps - zero, 1, 4, 64), trajectory.shape
        io[f"flat125_{steps}.trajectory"] = np.ascontiguousarray(trajectory)
        io[f"flat125_{steps}.t"] = np.ascontiguousarray(times)
        vs[f"flat125_{steps}.t_vs_schedule"] = float(np.max(np.abs(
            times - ref[f"schedule.flat125.{steps}.t"][zero:steps])))
        if steps == 16:
            calls16, zero16 = calls, zero
        print(f"  flat125 at {steps} steps, {time.time() - t0:.0f} s", flush=True)

    ts, outs = [], []
    for k, j in enumerate(ref["velocity.j"]):
        t = calls16[int(j) - zero16]["t"][0]
        ts.append(float(t))
        outs.append(velocity(m, ref["velocity.x"][k], ref["flow.mu"], t, ref["flow.cond"]))
    io["velocity.t"] = np.array(ts, dtype=np.float32)
    io["velocity.out"] = np.ascontiguousarray(np.stack(outs), dtype=np.float32)
    vs["velocity.out"] = relative_gap(io["velocity.out"], ref["velocity.out"])

    meta = {**pins, "generator": "validation/tools/gen_voxcpm_torch_fixtures.py",
            "row": args.row, "weights": ROWS[args.row], "compute": "f32", "device": "cpu",
            "threads": str(THREADS), "inputs_from": REFERENCE, "inputs_sha256": REFERENCE_SHA256,
            "takes": ref_meta["takes"], "config_overrides": json.dumps(CONFIG_OVERRIDES),
            "vs_caramel": json.dumps(vs, sort_keys=True)}
    name = f"{args.row}.torch.safetensors"
    caramel_ref.write_safetensors(OUT / name, io, meta)
    print(json.dumps({"vs_caramel": vs}, indent=1, sort_keys=True))
    p = OUT / name
    print(f"    {caramel_ref.sha256(p)}  {p.name} ({p.stat().st_size} bytes)")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
