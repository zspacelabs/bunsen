#!/usr/bin/env python3
"""Generate the voxcpm toy fixtures: a tiny Caramel-2 in the release's layouts, run by caramel.py.

Run once; commit the outputs. Regenerating is not part of CI. The reference runtime (venv, pins,
the `caramel.py` checkout) is `caramel_ref.py`'s; with it set up:

    venv/bin/python -I validation/tools/gen_voxcpm_toy_fixtures.py --caramel CHECKOUT \\
        --work WORK_DIR

With `--release-headers WEIGHTS_DIR` (the release's files, `naklecha/caramel-2` @ c9d3330b, their
sha256s checked) it writes only the release's header snapshot (below) and exits; nothing runs.

`WORK_DIR` receives a copy of the toy under the release's own file names, which
`caramel.CaramelEngine` loads (strictly) as it loads the release. Everything runs on the CPU
behind `caramel_ref`'s f32 shim (the bf16-stored toy weights widened exactly, the compute in
f32), in a few seconds. Seeded and deterministic: a regeneration is byte-identical.

Pinned versions used to produce the committed fixtures (every file's `__metadata__` carries
them): `caramel.py` sha256 d9950fca... (`naklecha/caramel-2` f44268e), mlx 0.32.5 (mlx-cpu),
tokenizers 0.22.2, numpy 2.2.6, scipy 1.15.3, soundfile 0.13.1, pyloudnorm 0.2.0, Python 3.12,
Linux x86_64.

The toy (`TOY_CONFIG`): a 2-layer base LM (width 32, 4 query heads over 2 key/value heads of 8,
vocabulary 128) and a 2-layer residual LM without rotary; a 2-layer LocEnc of width 16 and a
3-layer LocDiT of width 24 (both 4 heads of 8 over the backbone's 2 key/value heads, so the
query width is apart from the model width, as the release's); FSQ to 8 levels at scale 9;
patches of 2 latents of 8; a vocoder of rates `[3, 2]` (hop 6) over widths 16, 8, 4. The rotary
uses the long factors (`max_pos` 4096 over `rope_orig_max_pos` 1024, so its magnitude is
`sqrt(1 + ln 4 / ln 1024)`, about 1.095, derived), the short and long lists apart: a reader
that picked the wrong list or dropped the magnitude fails. `max_length` is 48, so the patch cap
is clamped by the cache (take A) and by the text (take B). Two voices: `caramel-2-female`
(a 5-row prefix) and `caramel-2-male` (3 rows).

The self-checks, run before anything is written (their gaps in `toy.io`'s metadata
`self_checks`):

- MLX's `"causal"` mask with keys past the queries (a chunk over a cached prefix) equals the
  explicit bottom-right-aligned additive mask, and differs from the top-left one;
- on the toy, each LM's chunked prefill over a voice prefix (the `"causal"` path) equals the
  same tokens run one at a time through `TransformerStack.step` with the explicit mask;
- the generator's take loop calls the release's own compiled step functions
  (`_get_flow_step`, `_get_ar_step`) and gives exactly the patches `CaramelEngine._patches`
  yields for the same seed: the recorded noise is the take's;
- the `dac` weights, transposed to bunsen's layouts, run through an independent float64
  numpy decoder (PyTorch conventions), give the reference's audio;
- every parameter, voice prefix and output is float32 (the shim reached them all).

Outputs, under `crates/public/bunsen/testdata/voxcpm/` (the safetensors files' metadata: the
pins, `generator`, `compute` `f32-shim`, `device` `cpu`, `seed`; JSON where structured):

The kit's files, in the release's layouts (`[c2tts_interop]` reads them):

`toy.config.json`
    The toy's `config.json`, in Caramel's own schema (the release's keys, in its order).
`toy.model.safetensors`
    The acoustic model, bf16, under the release's names: q/k/v and gate/up split
    (`self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`), `feat_decoder.estimator.*`,
    `feat_encoder.special_token` `[1, 1, 1, 16]`; 118 tensors.
`toy.vocoder.safetensors`
    The vocoder, f32, under the release's names and MLX layouts (conv `[O, K, I/g]`, transposed
    conv `[O, K, I]`, Snake and affine `[1, 1, C]`): `in0` (depthwise k7), `in1`
    (pointwise), `b{i}.{sr_scale,sr_bias,up_a,up_w,up_b}`, `b{i}.r{j}.{a0,w1,b1,a2,w3,b3}`,
    `out.{a,w,b}`; 53 tensors.
`toy.voices.safetensors`
    Per voice `{voice}.bk`, `.bv` `[2, 1, 2, T, 8]`, `.rk`, `.rv` `[2, 1, 2, T, 8]` (bf16) and
    `.vec` `[8]` (f32).
`toy.tokenizer.json`
    A word-level `tokenizers` file (`<unk>` 0, `<s>` 1, `</s>` 2, words from 3; whitespace and
    punctuation split), standing in for the release's: the toy's ids stay under 101.
`toy.io.safetensors`
    The reference's inputs and outputs (no weights; f32 unless marked), with metadata `files`
    (every other file's sha256), `config`, `prompts`, `take_a`, `take_b`, `batch2`,
    `self_checks`:
    - `prompt.{case}.ids` (I32): `CaramelTokenizer.encode` of the case's prompt text, then
      `audio_start` (101), as `_prepare_prefix` builds it; the cases (metadata `prompts`: text,
      tone, prompt text) cover a plain text, whitespace runs, a release tone, a free-text tone,
      each pause tag, a tag alone, a tone with a tag, and an undeclared `<p:300>` (ordinary
      text). Pause ids are 73442-73444, past the toy's vocabulary: prompts only. `[c2tts_model]`
    - `local_encoder.input` `[1, 3, 2, 8]`, `local_encoder.output` `[1, 3, 16]`: `PatchEncoder`
      on fixed patches. `[c2tts_local]`
    - `time_table.{16,7}` `[n, 24]`: `FlowEstimator.time_table` over `cosine125_180`'s times.
    - `velocity.{j, x, out}`: `FlowEstimator.velocity` at take A's patch 1 (its `mu` and the
      previous patch as `cond`), at evaluated steps `j` (I32 `[3]`) 1, 8, 15 of 16, from the
      ODE's state `x` `[3, 1, 2, 8]`: `out` `[3, 2, 2, 8]`, cond then uncond rows.
      `[c2tts_local]`
    - `flow16.trajectory` `[15, 1, 2, 8]`, `flow7.trajectory` `[6, 1, 2, 8]`: one ODE patch
      (take A's patch 1: its noise, `mu`, `cond`) through the release's compiled flow step at
      16 and 7 steps (`cosine125_180`), the state after each evaluated step; the last row of
      `flow16` is take A's patch 1. `[c2tts_local]`
    - `take_{a,b}.*`, a take each (metadata `take_{a,b}`: voice, tone, text, prompt text,
      steps, schedule, seed, voice prefix length, `prefix_len`, `cap`, `cache_len`, `zero`,
      patches, whether the stop head ended it): `ids` (I32); `noise` `[cap, 1, 2, 8]`, as the
      release draws it; `prefill.base_hidden`, `.residual_input`, `.residual_hidden`
      `[1, n, 32]` (the text positions; `base_hidden` normed); `prefill.{base,residual}_{k,v}`
      `[2, 1, 2, prefix_len, 8]` (the voice prefix, then the text's keys and values);
      `steps.*` per patch `i` of `N`: `lm_h`, `res_h` `[N + 1, 32]` (before step `i`; the last
      after the final step), `mu` `[N, 2, 24]`, `stop_logits` `[N, 2]` (from the pre-step
      `lm_h`), `stop` (I32 `[N]`), `emb` `[N, 32]` (`enc_to_lm(LocEnc(patch))`), `base_out`
      `[N, 32]` (normed, unquantized), `levels` `[N, 8]` (FSQ's pre-round `tanh(in_proj) *
      scale`), `res_in` `[N, 32]`, `{base,residual}_{k,v}_row` `[N, 2, 1, 2, 8]` (the cache
      rows the step wrote at `prefix_len + i`), `patches` `[N, 2, 8]`; `audio` (the vocoder
      over the patches, whole). Take A: the female voice, tone `happy`, 16 steps,
      `cosine125_180`, seed 697 (`generate`'s settings, best of 1); the stop head ends it
      after 7 patches (cap 21). Take B: the male voice, no tone, 7 steps, seed 697 (`stream`'s
      settings); its stop at patch 0 is ignored (the `i > 2` rule) and it runs to its cap, 34
      patches. `[c2tts_backbone]`, `[c2tts_model]`
    - `take_b.stream` `[samples]` and `take_b.stream_chunks` (I32): `CaramelEngine.stream`'s
      chunks (2 patches each), joined, and their lengths. `[c2tts_stream]`
    - `batch2.*`: take A's request at best of 2 (`_patches_batch`, seeds 697 and 698 over one
      prefill): `noise` `[cap, 2, 2, 8]`, `patches.{0,1}`, `done` (I32 `[2]`).
      `[c2tts_model]`, `[c2tts_best_of]`

The general pieces, in bunsen's record names and layouts:

`rope.safetensors`
    `RotaryTable`'s tables, `{case}.cos`, `{case}.sin` `[n, D]` (bunsen's `Halves` layout) at
    `{case}.positions` (I32), per case (metadata `{case}`: head dim, theta, `max_pos`,
    `orig_max_pos`, both factor lists, the table length): `toy` (the toy model's: long factors,
    magnitude about 1.095; 64 rows, the local stacks' table and the LM's first 48), `short`
    (the toy's lists with `max_pos == orig_max_pos`: short factors, magnitude 1), `wide`
    (head 128, theta 1e4, 32768 over 32768 as the release, a release-shaped factor curve; 12
    rows up to position 8191). `[c2tts_longrope]`
`timestep.safetensors`
    `FlowEstimator._sin_emb`: `t` `[18]` (`cosine125_180`'s 17 16-step times and 0.3) with
    `embedding.24` `[18, 24]` (the toy LocDiT's width), and `t_wide` `[4]` with
    `embedding.1024` `[4, 1024]` (the release's width); f32, before the release's bf16 cast.
    `[c2tts_timestep]`
`fsq.safetensors`
    The toy's FSQ (`BottleneckQuantizer`) as a `ScalarQuantizationBottleneck` record:
    `{in,out}_proj.{weight,bias}` (`[out, in]`, PyTorch's layout); `io.x` `[6, 32]` (the last
    row large, saturating `tanh`), `io.levels` `[6, 8]` (pre-round), `io.rounded`, `io.y`
    `[6, 32]`; `io.ties.in`, `io.ties.out`: `mx.round` on halves (metadata `round_ties`:
    `even`, as numpy's and burn's). `[c2tts_fsq]`
`dac.safetensors`
    The toy vocoder (`toy.vocoder.safetensors`'s weights) as a `DacDecoder` record with the
    Caramel options, named as PLAN.md §2.5 names them: `input.conv.*`
    (depthwise, `[8, 1, 7]`), `input_pointwise.conv.*` (`[16, 8, 1]`),
    `blocks.{i}.input_affine.{scale,bias}` `[C_in]`, `blocks.{i}.act.alpha`,
    `blocks.{i}.upsample.conv.{weight,bias}` (`[C_in, C_out, 2r]`),
    `blocks.{i}.residuals.{j}.{act1.alpha, conv1.conv.*, act2.alpha, conv2.conv.*}` (conv1
    depthwise `[C, 1, 7]`, dilations 1, 3, 9), `output_act.alpha`, `output.conv.*`; conv
    weights `[O, I/g, K]` (burn's and PyTorch's); plain Snake (`alpha` as is, no `beta`).
    `io.latents` `[1, 8, 16]` (`[B, C, T]`), `io.audio` `[1, 1, 96]` (`CaramelVocoder.decode`),
    `io.stream.{1,2,3}` `[1, 1, 96]` (the same latents decoded in chunks of 1, 2, 3 patches
    with its carried state, joined). `[c2tts_dac_opts]`
`flow.safetensors`
    `_guidance_schedule`, `schedule.{name}.{n}.{t,w,dt}` (`t` `[n + 1]`, `w` and `dt` `[n]`,
    f32) and `.zero` (I32 `[1]`) for the four presets at n = 2, 7, 10, 16, 49; CFG-zero*
    through the release's compiled flow step on given velocities, `combine.{case}.{x, velocity,
    w, dt, out}` (`velocity` `[2B, 2, 8]`, cond rows then uncond): `b1`, `b2`, and `guided`
    (`x` zero, `dt` one: `out` is minus the guided velocity). `[c2tts_cfm]`

The release's header snapshot, under `crates/public/bunsen/testdata/voxcpm-release/`
(`--release-headers`):

`caramel-2.headers.json`
    `source` (the repo, revision and each file's sha256), the release's `config.json` as it is,
    and the headers of its `model.safetensors` (415 tensors), `vocoder.safetensors` (145) and
    `voices.safetensors` (10): each tensor's `dtype` and `shape`, no data. The kit holds the
    release to its model from these alone (`[c2tts_interop]`), without the 2.4 GB of weights.

Output sha256s of the committed files (the generator prints them):

    b708fe9eff01217834fc19526556278c94346309c14a425432f2fc95a135c169  dac.safetensors
    a73bd4fa11804db6ee990b5261eaa4f30eb02913e2a0e8e4e151aa1b7dff3601  flow.safetensors
    3ceb1bb471040880ca206fb35b4e789cb97380ce97e739e68b02110c386b81cb  fsq.safetensors
    051c534393d82421edcb28b1fa034c318a61505e1f41744af2b8eb731787122d  rope.safetensors
    6bc72208354ee6131b18b0f7e81e82faa0fdea7e960663b44ca12045e050a027  timestep.safetensors
    46b643f1cc4e12998b33faf90841c03d9a322456a72652fcafcb2ad6b734109e  toy.config.json
    047967859f724323de402c01dfb2ea336a15a5f631435fc11ac615c8b57b684b  toy.io.safetensors
    1a8588e47d2ec261d5bf587ae95ded1b67f49a74199c15caedbd02b55e242dac  toy.model.safetensors
    5184dfcfd99f4786134ed9067e63a21c25c7d233160cd56366ee2595b9f55c2f  toy.tokenizer.json
    208f88f0bfb907dd3369f6f14e911e04e791cf0e3f2ffa9041814b18a8c20309  toy.vocoder.safetensors
    566652c32e017a19e11ba3f37fcbc9945c4564e7335a1563dd10c4e9795ee7af  toy.voices.safetensors
"""

import argparse
import json
import math
import pathlib
import shutil
import struct
import sys
import types

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import caramel_ref  # noqa: E402
from caramel_ref import Bf16, to_numpy, write_json, write_safetensors  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "crates/public/bunsen/testdata/voxcpm"
RELEASE_OUT = ROOT / "crates/public/bunsen/testdata/voxcpm-release"
RELEASE = "naklecha/caramel-2"
RELEASE_REVISION = "c9d3330b"

SEED = 7006
"""The weights' seed; each piece draws from its own stream, `SEED + k`. Chosen by a search over
6970-7030: take A ends on the stop head (after 7 patches) and take B runs to its cap past a
stop at patch 0 that the `i > 2` rule ignores, so both endings and the rule are covered."""

FEAT, PATCH, HEAD = 8, 2, 8
SHORT_FACTOR = [1.0, 1.25, 2.0, 3.5]
LONG_FACTOR = [1.0, 1.5, 3.0, 6.0]

TOY_CONFIG = {
    "model": "caramel-2-toy",
    "sample_rate": 150,
    "patch_size": PATCH,
    "feat_dim": FEAT,
    "max_length": 48,
    "fsq_dim": 8,
    "fsq_scale": 9,
    "backbone": {
        "vocab_size": 128,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_layers": 2,
        "num_heads": 4,
        "num_kv_heads": 2,
        "head_dim": HEAD,
        "rms_eps": 1e-05,
        "rope_theta": 10000,
        "max_pos": 4096,
        "rope_orig_max_pos": 1024,
        "rope_short_factor": SHORT_FACTOR,
        "rope_long_factor": LONG_FACTOR,
        "residual_layers": 2,
        "residual_no_rope": True,
    },
    "encoder": {
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_layers": 2,
        "num_heads": 4,
        "head_dim": HEAD,
    },
    "flow": {
        "hidden_size": 24,
        "intermediate_size": 40,
        "num_layers": 3,
        "num_heads": 4,
        "head_dim": HEAD,
    },
    "vocoder_rates": [3, 2],
}
"""The toy's `config.json`, in Caramel's schema; `sample_rate` is the hop (6, derived) at 25
latents a second."""

VOCODER_WIDTH = 16
VOICE_LENGTHS = {"caramel-2-female": 5, "caramel-2-male": 3}

WORDS = [
    "Hello", "hello", "world", "this", "is", "a", "toy", "test", "of", "the", "voice", "speak",
    "slowly", "and", "clearly", "warm", "smiling", "cheerful", "tone", ",", ".", "!", "?", "(",
    ")", "<", ">", ":", "p", "300",
]
"""The toy tokenizer's words, ids 3 onward."""

PROMPTS = {
    "plain": ("hello world.", None),
    "whitespace": ("  hello \n\t world   .  ", None),
    "tone_release": ("hello world.", "happy"),
    "tone_free": ("hello world.", "speak slowly and clearly"),
    "pauses": ("hello <p:200> world<p:500>.<p:900>toy", None),
    "tag_alone": ("<p:500>", None),
    "tone_pause": ("hello<p:200>world", "happy"),
    "undeclared": ("hello <p:300> world.", None),
}
"""Prompt cases: (text, tone); a tone is a release name (`STYLES`) or free text."""

TAKES = {
    "take_a": dict(text="Hello, this is a toy test of the voice.", voice="caramel-2-female",
                   style="happy", steps=16, schedule="cosine125_180", seed=697),
    "take_b": dict(text="hello world.", voice="caramel-2-male", style="normal", steps=7,
                   schedule="cosine125_180", seed=697),
}

SCHEDULE_STEPS = (2, 7, 10, 16, 49)
VELOCITY_STEPS = (1, 8, 15)
DAC_FRAMES = 16

def init(rng, shape, kind: str) -> np.ndarray:
    """Seeded values for a tensor of `shape`: `matrix` N(0, 1) / sqrt(fan-in) (the last
    axes after the first), `norm` 1 + 0.2 N(0, 1), `bias` 0.1 N(0, 1), `unit` N(0, 1),
    `alpha` U(0.5, 1.5) (Snake's frequency, positive), `output` a tenth of `matrix` (the
    vocoder's last conv, so that its `tanh` is not saturated)."""
    if kind == "matrix":
        return rng.standard_normal(shape) / math.sqrt(int(np.prod(shape[1:])))
    if kind == "output":
        return 0.1 * rng.standard_normal(shape) / math.sqrt(int(np.prod(shape[1:])))
    if kind == "norm":
        return 1.0 + 0.2 * rng.standard_normal(shape)
    if kind == "bias":
        return 0.1 * rng.standard_normal(shape)
    if kind == "unit":
        return rng.standard_normal(shape)
    if kind == "alpha":
        return rng.uniform(0.5, 1.5, shape)
    raise ValueError(kind)


def stack_shapes(prefix: str, layers: int, hidden: int, inter: int, heads: int, kv: int,
                 head: int) -> dict:
    shapes = {}
    for i in range(layers):
        p = f"{prefix}.layers.{i}."
        shapes[p + "input_layernorm.weight"] = ([hidden], "norm")
        shapes[p + "post_attention_layernorm.weight"] = ([hidden], "norm")
        shapes[p + "self_attn.q_proj.weight"] = ([heads * head, hidden], "matrix")
        shapes[p + "self_attn.k_proj.weight"] = ([kv * head, hidden], "matrix")
        shapes[p + "self_attn.v_proj.weight"] = ([kv * head, hidden], "matrix")
        shapes[p + "self_attn.o_proj.weight"] = ([hidden, heads * head], "matrix")
        shapes[p + "mlp.gate_proj.weight"] = ([inter, hidden], "matrix")
        shapes[p + "mlp.up_proj.weight"] = ([inter, hidden], "matrix")
        shapes[p + "mlp.down_proj.weight"] = ([hidden, inter], "matrix")
    shapes[f"{prefix}.norm.weight"] = ([hidden], "norm")
    return shapes


def linear(name: str, out: int, inp: int, bias: bool = True) -> dict:
    shapes = {f"{name}.weight": ([out, inp], "matrix")}
    if bias:
        shapes[f"{name}.bias"] = ([out], "bias")
    return shapes


def model_shapes(c: dict) -> dict:
    """The release's `model.safetensors` names and shapes, at the toy's sizes."""
    b, e, f = c["backbone"], c["encoder"], c["flow"]
    h, kv, feat = b["hidden_size"], b["num_kv_heads"], c["feat_dim"]
    shapes = {"base_lm.embed_tokens.weight": ([b["vocab_size"], h], "unit")}
    shapes.update(stack_shapes("base_lm", b["num_layers"], h, b["intermediate_size"],
                               b["num_heads"], kv, b["head_dim"]))
    shapes.update(stack_shapes("residual_lm", b["residual_layers"], h, b["intermediate_size"],
                               b["num_heads"], kv, b["head_dim"]))
    he, hf = e["hidden_size"], f["hidden_size"]
    shapes["feat_encoder.special_token"] = ([1, 1, 1, he], "unit")
    shapes.update(linear("feat_encoder.in_proj", he, feat))
    shapes.update(stack_shapes("feat_encoder.encoder", e["num_layers"], he,
                               e["intermediate_size"], e["num_heads"], kv, e["head_dim"]))
    est = "feat_decoder.estimator"
    shapes.update(linear(f"{est}.in_proj", hf, feat))
    shapes.update(linear(f"{est}.cond_proj", hf, feat))
    shapes.update(linear(f"{est}.out_proj", feat, hf))
    for mlp in ("time_mlp", "delta_time_mlp"):
        shapes.update(linear(f"{est}.{mlp}.linear_1", hf, hf))
        shapes.update(linear(f"{est}.{mlp}.linear_2", hf, hf))
    shapes.update(stack_shapes(f"{est}.decoder", f["num_layers"], hf, f["intermediate_size"],
                               f["num_heads"], kv, f["head_dim"]))
    shapes.update(linear("fsq_layer.in_proj", c["fsq_dim"], h))
    shapes.update(linear("fsq_layer.out_proj", h, c["fsq_dim"]))
    shapes.update(linear("enc_to_lm_proj", h, he))
    shapes.update(linear("lm_to_dit_proj", hf, h))
    shapes.update(linear("res_to_dit_proj", hf, h))
    shapes.update(linear("fusion_concat_proj", h, 2 * h))
    shapes.update(linear("stop_proj", h, h))
    shapes.update(linear("stop_head", 2, h, bias=False))
    return shapes


def vocoder_shapes(c: dict) -> dict:
    """The release's `vocoder.safetensors` names and MLX shapes, at the toy's sizes."""
    feat, width = c["feat_dim"], VOCODER_WIDTH
    shapes = {
        "in0.w": ([feat, 7, 1], "matrix"), "in0.b": ([feat], "bias"),
        "in1.w": ([width, 1, feat], "matrix"), "in1.b": ([width], "bias"),
    }
    cin = width
    for i, rate in enumerate(c["vocoder_rates"]):
        cout = cin // 2
        p = f"b{i}"
        shapes[f"{p}.sr_scale"] = ([1, 1, cin], "norm")
        shapes[f"{p}.sr_bias"] = ([1, 1, cin], "bias")
        shapes[f"{p}.up_a"] = ([1, 1, cin], "alpha")
        shapes[f"{p}.up_w"] = ([cout, 2 * rate, cin], "matrix")
        shapes[f"{p}.up_b"] = ([cout], "bias")
        for j in range(3):
            r = f"{p}.r{j}"
            shapes[f"{r}.a0"] = ([1, 1, cout], "alpha")
            shapes[f"{r}.w1"] = ([cout, 7, 1], "matrix")
            shapes[f"{r}.b1"] = ([cout], "bias")
            shapes[f"{r}.a2"] = ([1, 1, cout], "alpha")
            shapes[f"{r}.w3"] = ([cout, 1, cout], "matrix")
            shapes[f"{r}.b3"] = ([cout], "bias")
        cin = cout
    shapes.update({"out.a": ([1, 1, cin], "alpha"), "out.w": ([1, 7, cin], "output"),
                   "out.b": ([1], "bias")})
    return shapes


def draw(shapes: dict, seed: int) -> dict:
    """Each tensor of `shapes`, in name order, from one stream."""
    rng = np.random.default_rng(seed)
    return {k: init(rng, shape, kind).astype(np.float32)
            for k, (shape, kind) in sorted(shapes.items())}


def toy_voices(c: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    b = c["backbone"]
    out = {}
    for voice, length in VOICE_LENGTHS.items():
        for key, layers in (("bk", b["num_layers"]), ("bv", b["num_layers"]),
                            ("rk", b["residual_layers"]), ("rv", b["residual_layers"])):
            shape = (layers, 1, b["num_kv_heads"], length, b["head_dim"])
            out[f"{voice}.{key}"] = Bf16(rng.standard_normal(shape))
        out[f"{voice}.vec"] = rng.standard_normal(c["feat_dim"]).astype(np.float32)
    return out


def toy_tokenizer() -> str:
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    vocab.update({w: 3 + i for i, w in enumerate(WORDS)})
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return json.dumps(json.loads(tok.to_str()), indent=2) + "\n"


def dac_record(voc: dict, rates) -> dict:
    """The vocoder's tensors under `DacDecoder`'s record names, in burn's layouts."""
    conv = lambda w: np.ascontiguousarray(w.transpose(0, 2, 1))  # [O, K, I/g] -> [O, I/g, K]
    vec = lambda a: np.ascontiguousarray(a.reshape(-1))
    out = {
        "input.conv.weight": conv(voc["in0.w"]), "input.conv.bias": voc["in0.b"],
        "input_pointwise.conv.weight": conv(voc["in1.w"]),
        "input_pointwise.conv.bias": voc["in1.b"],
    }
    for i in range(len(rates)):
        p, q = f"b{i}", f"blocks.{i}"
        out[f"{q}.input_affine.scale"] = vec(voc[f"{p}.sr_scale"])
        out[f"{q}.input_affine.bias"] = vec(voc[f"{p}.sr_bias"])
        out[f"{q}.act.alpha"] = vec(voc[f"{p}.up_a"])
        # MLX's transposed conv [O, K, I] -> burn's / PyTorch's [I, O, K].
        out[f"{q}.upsample.conv.weight"] = np.ascontiguousarray(
            voc[f"{p}.up_w"].transpose(2, 0, 1))
        out[f"{q}.upsample.conv.bias"] = voc[f"{p}.up_b"]
        for j in range(3):
            r, s = f"{p}.r{j}", f"{q}.residuals.{j}"
            out[f"{s}.act1.alpha"] = vec(voc[f"{r}.a0"])
            out[f"{s}.conv1.conv.weight"] = conv(voc[f"{r}.w1"])
            out[f"{s}.conv1.conv.bias"] = voc[f"{r}.b1"]
            out[f"{s}.act2.alpha"] = vec(voc[f"{r}.a2"])
            out[f"{s}.conv2.conv.weight"] = conv(voc[f"{r}.w3"])
            out[f"{s}.conv2.conv.bias"] = voc[f"{r}.b3"]
    out["output_act.alpha"] = vec(voc["out.a"])
    out["output.conv.weight"] = conv(voc["out.w"])
    out["output.conv.bias"] = voc["out.b"]
    return out


def numpy_dac(rec: dict, rates, z: np.ndarray) -> np.ndarray:
    """An independent float64 decoder over `dac_record`'s layouts, by PyTorch's conventions
    (a conv is a cross-correlation, `[O, I/g, K]`; a transposed conv scatters `[I, O, K]`),
    causal; `z` `[C, T]`, returns `[samples]`."""
    r = {k: v.astype(np.float64) for k, v in rec.items()}

    def snake(x, a):
        return x + (1.0 / (a + 1e-9))[:, None] * np.sin(a[:, None] * x) ** 2

    def cconv(x, w, b, dil=1):
        o, ig, k = w.shape
        groups = x.shape[0] // ig
        t = x.shape[1]
        xp = np.pad(x, ((0, 0), ((k - 1) * dil, 0)))
        y = np.zeros((o, t))
        per = o // groups
        for oc in range(o):
            g = oc // per
            for kk in range(k):
                y[oc] += w[oc, :, kk] @ xp[g * ig:(g + 1) * ig, kk * dil:kk * dil + t]
        return y + b[:, None]

    def tconv(x, w, b, rate):
        _, o, k = w.shape
        t = x.shape[1]
        y = np.zeros((o, (t - 1) * rate + k))
        for i in range(t):
            y[:, i * rate:i * rate + k] += np.einsum("i,iok->ok", x[:, i], w)
        return y[:, :t * rate] + b[:, None]

    x = cconv(z.astype(np.float64), r["input.conv.weight"], r["input.conv.bias"])
    x = cconv(x, r["input_pointwise.conv.weight"], r["input_pointwise.conv.bias"])
    for i, rate in enumerate(rates):
        q = f"blocks.{i}"
        x = x * r[f"{q}.input_affine.scale"][:, None] + r[f"{q}.input_affine.bias"][:, None]
        x = tconv(snake(x, r[f"{q}.act.alpha"]), r[f"{q}.upsample.conv.weight"],
                  r[f"{q}.upsample.conv.bias"], rate)
        for j, dil in enumerate((1, 3, 9)):
            s = f"{q}.residuals.{j}"
            y = cconv(snake(x, r[f"{s}.act1.alpha"]), r[f"{s}.conv1.conv.weight"],
                      r[f"{s}.conv1.conv.bias"], dil)
            x = x + cconv(snake(y, r[f"{s}.act2.alpha"]), r[f"{s}.conv2.conv.weight"],
                          r[f"{s}.conv2.conv.bias"])
    x = cconv(snake(x, r["output_act.alpha"]), r["output.conv.weight"], r["output.conv.bias"])
    return np.tanh(x[0])


class Recorder:
    """Wraps a `CaramelTokenizer`, keeping what `encode` was last given."""

    def __init__(self, tokenizer):
        self.inner = tokenizer
        self.last = None

    def encode(self, text):
        self.last = text
        return self.inner.encode(text)


def prompt_text(caramel, text: str, tone) -> str:
    """The text `_prepare_prefix` tokenizes, `({tone}){text}` or the text alone; `tone` a
    release name (`STYLES`), free text, or None. The callers check it against what the
    release's `_prepare_prefix` gave its tokenizer (`Recorder`) wherever the toy can run it."""
    tone = "" if tone is None else caramel.STYLES.get(tone, tone)
    return f"({tone}){text}" if tone else text


def self_check_prefill_steps(caramel, engine, ids, voice) -> dict:
    """Each LM's chunked prefill over the voice prefix (MLX's `"causal"` with a past KV) is
    the tokens run one at a time through `TransformerStack.step` with the explicit additive
    mask the AR step builds (`idx <= pos`). Returns the gaps."""
    mx = caramel.mx
    m = engine.model
    v = engine.voices[voice]
    t0, n = int(v["bk"].shape[3]), len(ids)
    emb = m.base_lm.embed_tokens(mx.array(np.array(ids, dtype=np.int32)[None, :]))
    base, _ = m.base_lm(emb, causal=True, past_kvs=(v["bk"], v["bv"]), pos_offset=t0)
    res_in = m.fusion_concat_proj(mx.concatenate([base, mx.zeros_like(base)], axis=-1))
    res, _ = m.residual_lm(res_in, causal=True, past_kvs=(v["rk"], v["rv"]), pos_offset=t0)
    gaps = {}
    for name, stack, x, want, (pk, pv) in (
        ("base", m.base_lm, emb, base, ("bk", "bv")),
        ("residual", m.residual_lm, res_in, res, ("rk", "rv")),
    ):
        layers = len(stack.layers)
        pad = [(0, 0), (0, 0), (0, n), (0, 0)]
        kcs = [mx.pad(v[pk][i], pad) for i in range(layers)]
        vcs = [mx.pad(v[pv][i], pad) for i in range(layers)]
        rows = []
        for t in range(n):
            pos = t0 + t
            mask = mx.where(mx.arange(t0 + n) <= pos, mx.array(0.0, dtype=mx.float32),
                            mx.array(-1e9, dtype=mx.float32))[None, None, None, :]
            h, kcs, vcs = stack.step(x[:, t:t + 1], kcs, vcs, mx.array(pos, dtype=mx.int32),
                                     mask)
            rows.append(h)
        gap = float(mx.max(mx.abs(mx.concatenate(rows, axis=1) - want)).item())
        assert gap <= 1e-5, f"{name} prefill vs steps: {gap}"
        gaps[f"{name}_prefill_vs_steps_gap"] = gap
    return gaps


def run_take(caramel, engine, take: dict) -> tuple:
    """A take through the release's prefill and compiled step functions, recording every
    step; checked bitwise against `CaramelEngine._patches`."""
    mx, nn = caramel.mx, caramel.nn
    m = engine.model
    text, voice, style = take["text"], take["voice"], take["style"]
    steps, schedule, seed = take["steps"], take["schedule"], take["seed"]
    recorder = Recorder(engine.tokenizer)
    engine.tokenizer = recorder
    lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len = engine._prepare_prefix(
        text, voice, style, schedule)
    engine.tokenizer = recorder.inner
    ids = recorder.inner.encode(recorder.last) + [caramel.AUDIO_START_ID]
    assert recorder.last == prompt_text(caramel, text, style), recorder.last
    mx.random.seed(int(seed))
    dts, ws, t_embs, zero = engine._get_schedule(steps, schedule)
    flow_step = engine._get_flow_step(1)
    ar_step = engine._get_ar_step(cache_len, 1)
    noise = mx.random.normal((cap, 1, engine.patch_size, engine.feat_dim), dtype=mx.bfloat16)
    mx.eval(lm_h, res_h, prefix_cond, noise, *caches)

    v = engine.voices[voice]
    t0 = int(v["bk"].shape[3])
    nb, nr = len(m.base_lm.layers), len(m.residual_lm.layers)
    tok = mx.array(np.array(ids, dtype=np.int32)[None, :])
    enc_out, _ = m.base_lm(m.base_lm.embed_tokens(tok), causal=True,
                           past_kvs=(v["bk"], v["bv"]), pos_offset=t0)
    res_in = m.fusion_concat_proj(mx.concatenate([enc_out, mx.zeros_like(enc_out)], axis=-1))
    res_out, _ = m.residual_lm(res_in, causal=True, past_kvs=(v["rk"], v["rv"]),
                               pos_offset=t0)
    assert mx.array_equal(enc_out[:, -1, :], lm_h) and mx.array_equal(res_out[:, -1, :], res_h)
    kv = lambda cs: np.stack([to_numpy(c[:, :, :prefix_len, :]) for c in cs])
    for c in caches:
        assert not np.any(to_numpy(c[:, :, prefix_len:, :])), "a cache's padding is not zero"
    io = {
        "ids": np.array(ids, dtype=np.int32),
        "noise": to_numpy(noise),
        "prefill.base_hidden": to_numpy(enc_out),
        "prefill.residual_input": to_numpy(res_in),
        "prefill.residual_hidden": to_numpy(res_out),
        "prefill.base_k": kv(caches[:nb]),
        "prefill.base_v": kv(caches[nb:2 * nb]),
        "prefill.residual_k": kv(caches[2 * nb:2 * nb + nr]),
        "prefill.residual_v": kv(caches[2 * nb + nr:]),
    }
    rec = {k: [] for k in ("lm_h", "res_h", "mu", "stop_logits", "stop", "emb", "base_out",
                           "levels", "res_in", "base_k_row", "base_v_row", "residual_k_row",
                           "residual_v_row", "patches")}
    flows = {}
    patches, stopped = [], False
    for i in range(cap):
        mu = mx.concatenate([m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)],
                            axis=-1).reshape(1, 2, -1)
        both_mu = mx.concatenate([mu, mx.zeros_like(mu)], axis=0)
        cp = m.estimator.cond_proj(prefix_cond)
        both_cond = mx.concatenate([cp, cp], axis=0)
        x = noise[i]
        trajectory = []
        for j in range(zero, steps):
            x = flow_step(x, both_mu, t_embs[j], both_cond, ws[j], dts[j])
            trajectory.append(x)
        pred = x
        flows[i] = dict(x0=noise[i], mu=mu, both_mu=both_mu, both_cond=both_cond,
                        cond=prefix_cond, trajectory=trajectory)

        # The AR step's intermediates, through the model's own modules in the step's order;
        # checked against the compiled step's outputs below.
        stop_logits = m.stop_head(nn.silu(m.stop_proj(lm_h)))
        emb = m.enc_to_lm_proj(m.feat_encoder(pred[:, None, :, :]))
        pos = mx.array(prefix_len + i, dtype=mx.int32)
        mask = mx.where(mx.arange(cache_len, dtype=mx.int32) <= pos,
                        mx.array(0.0, dtype=mx.float32),
                        mx.array(-1e9, dtype=mx.float32))[None, None, None, :]
        base_out, _, _ = m.base_lm.step(emb, list(caches[:nb]), list(caches[nb:2 * nb]), pos,
                                        mask)
        levels = mx.tanh(m.fsq_layer.in_proj(base_out)) * m.fsq_layer.scale
        nlm_q = m.fsq_layer(base_out)
        rin = m.fusion_concat_proj(mx.concatenate([nlm_q, emb], axis=-1))

        rec["lm_h"].append(to_numpy(lm_h[0]))
        rec["res_h"].append(to_numpy(res_h[0]))
        rec["mu"].append(to_numpy(mu[0]))
        out = ar_step(lm_h, pred, pos, *caches)
        stop, lm_h, res_h, caches = out[0], out[1], out[2], out[3:]
        prefix_cond = pred
        mx.eval(stop, pred, lm_h, res_h, *caches)
        assert int(stop[0].item()) == int(mx.argmax(stop_logits, axis=-1)[0].item())
        gap = float(mx.max(mx.abs(nlm_q[:, 0, :] - lm_h)).item())
        assert gap <= 1e-5, f"step {i}: compiled lm_h vs modules: {gap}"
        rec["stop_logits"].append(to_numpy(stop_logits[0]))
        rec["stop"].append(int(stop[0].item()))
        rec["emb"].append(to_numpy(emb[0, 0]))
        rec["base_out"].append(to_numpy(base_out[0, 0]))
        rec["levels"].append(to_numpy(levels[0, 0]))
        rec["res_in"].append(to_numpy(rin[0, 0]))
        p = prefix_len + i
        row = lambda cs: np.stack([to_numpy(c[:, :, p, :]) for c in cs])
        rec["base_k_row"].append(row(caches[:nb]))
        rec["base_v_row"].append(row(caches[nb:2 * nb]))
        rec["residual_k_row"].append(row(caches[2 * nb:2 * nb + nr]))
        rec["residual_v_row"].append(row(caches[2 * nb + nr:]))
        rec["patches"].append(to_numpy(pred[0]))
        patches.append(pred)
        if i > 2 and int(stop[0].item()) == 1:
            stopped = True
            break
    rec["lm_h"].append(to_numpy(lm_h[0]))
    rec["res_h"].append(to_numpy(res_h[0]))

    released = list(engine._patches(text, voice, seed, steps, style, schedule))
    assert len(released) == len(patches)
    for a, b in zip(released, patches):
        assert mx.array_equal(a, b), "the take loop is not the release's"
    for k, values in rec.items():
        dtype = np.int32 if k == "stop" else np.float32
        io[f"steps.{k}"] = np.ascontiguousarray(np.stack(values).astype(dtype))
    audio = engine.vocoder.decode(mx.concatenate(patches, axis=1))
    io["audio"] = to_numpy(audio)
    levels = io["steps.levels"]
    logits = io["steps.stop_logits"]
    facts = dict(text=text, voice=voice, tone=style, prompt_text=recorder.last, steps=steps,
                 schedule=schedule, seed=seed, voice_prefix_len=t0, prefix_len=prefix_len,
                 cap=cap, cache_len=cache_len, zero=zero, patches=len(patches),
                 stopped=stopped,
                 min_level_to_boundary=float(np.min(np.abs(levels - np.floor(levels) - 0.5))),
                 min_stop_margin=float(np.min(np.abs(logits[:, 1] - logits[:, 0]))))
    ctx = dict(flows=flows, t_embs=t_embs, zero=zero, patches=patches, ids=ids)
    return io, facts, ctx


def flow_fixtures(caramel, engine, ctx) -> dict:
    """Take A's patch 1: one ODE patch at 16 and 7 steps, the velocity at three steps."""
    mx = caramel.mx
    est = engine.model.estimator
    f = ctx["flows"][1]
    io = {"flow16.trajectory": np.stack([to_numpy(x) for x in f["trajectory"]])}
    assert np.array_equal(io["flow16.trajectory"][-1], to_numpy(ctx["patches"][1]))
    dts, ws, t_embs, zero = engine._get_schedule(7, "cosine125_180")
    flow_step = engine._get_flow_step(1)
    x, trajectory = f["x0"], []
    for j in range(zero, 7):
        x = flow_step(x, f["both_mu"], t_embs[j], f["both_cond"], ws[j], dts[j])
        trajectory.append(to_numpy(x))
    io["flow7.trajectory"] = np.stack(trajectory)
    xs, outs = [], []
    for j in VELOCITY_STEPS:
        x = f["x0"] if j == ctx["zero"] else f["trajectory"][j - ctx["zero"] - 1]
        xs.append(to_numpy(x))
        outs.append(to_numpy(est.velocity(x, f["both_mu"], ctx["t_embs"][j], f["both_cond"])))
    io["velocity.j"] = np.array(VELOCITY_STEPS, dtype=np.int32)
    io["velocity.x"] = np.stack(xs)
    io["velocity.out"] = np.stack(outs)
    for steps in (16, 7):
        _, _, table, _ = engine._get_schedule(steps, "cosine125_180")
        io[f"time_table.{steps}"] = to_numpy(table)[:, 0, 0, :]
    rng = np.random.default_rng(SEED + 10)
    patches = mx.array(rng.standard_normal((1, 3, PATCH, FEAT)).astype(np.float32))
    io["local_encoder.input"] = to_numpy(patches)
    io["local_encoder.output"] = to_numpy(engine.model.feat_encoder(patches))
    return io


def prompt_fixtures(caramel, engine) -> tuple:
    io, facts = {}, {}
    for case, (text, tone) in PROMPTS.items():
        full = prompt_text(caramel, text, tone)
        ids = engine.tokenizer.encode(full) + [caramel.AUDIO_START_ID]
        if max(ids[:-1]) < TOY_CONFIG["backbone"]["vocab_size"]:
            # In the toy's vocabulary: the release's own `_prepare_prefix` tokenized the same.
            style = tone
            if tone is not None and tone not in caramel.STYLES:
                style = "toy_free"
                caramel.STYLES[style] = tone
            recorder = Recorder(engine.tokenizer)
            engine.tokenizer = recorder
            engine._prepare_prefix(text, "caramel-2-male", style or "normal", "cosine125_180")
            engine.tokenizer = recorder.inner
            caramel.STYLES.pop("toy_free", None)
            assert recorder.last == full, (recorder.last, full)
        io[f"prompt.{case}.ids"] = np.array(ids, dtype=np.int32)
        facts[case] = dict(text=text, tone=tone, prompt_text=full)
    return io, facts


def batch_fixtures(caramel, engine, take: dict, cap: int) -> tuple:
    mx = caramel.mx
    rows = engine._patches_batch(take["text"], take["voice"], take["seed"], take["steps"],
                                 take["style"], take["schedule"], 2)
    noises = []
    for k in range(2):
        mx.random.seed(int(take["seed"]) + k)
        noises.append(mx.random.normal((cap, 1, PATCH, FEAT), dtype=mx.bfloat16))
    io = {"batch2.noise": to_numpy(mx.concatenate(noises, axis=1))}
    for k, (patches, _) in enumerate(rows):
        # `_patches_batch` joins a row's patches along time: `[1, N * patch, feat]`.
        io[f"batch2.patches.{k}"] = to_numpy(patches[0]).reshape(-1, PATCH, FEAT)
    io["batch2.done"] = np.array([int(done) for _, done in rows], dtype=np.int32)
    return io, [int(p.shape[1]) // PATCH for p, _ in rows]


def rope_fixtures(caramel) -> tuple:
    curve = [1.0 + 30.0 / (1.0 + math.exp(-(i - 32) / 6.0)) for i in range(64)]
    cases = {
        "toy": dict(head_dim=HEAD, theta=10000.0, max_pos=4096, orig_max_pos=1024,
                    short_factor=SHORT_FACTOR, long_factor=LONG_FACTOR, cache_len=64,
                    positions=list(range(64))),
        "short": dict(head_dim=HEAD, theta=10000.0, max_pos=1024, orig_max_pos=1024,
                      short_factor=SHORT_FACTOR, long_factor=LONG_FACTOR, cache_len=64,
                      positions=list(range(64))),
        "wide": dict(head_dim=128, theta=10000.0, max_pos=32768, orig_max_pos=32768,
                     short_factor=curve, long_factor=[1.5 * c for c in curve], cache_len=8192,
                     positions=list(range(8)) + [63, 511, 4095, 8191]),
    }
    io, meta = {}, {}
    for case, c in cases.items():
        table = caramel.RotaryTable(c["head_dim"], c["theta"], c["max_pos"], c["orig_max_pos"],
                                    c["short_factor"], c["long_factor"], c["cache_len"])
        at = np.array(c["positions"], dtype=np.int32)
        io[f"{case}.positions"] = at
        io[f"{case}.cos"] = to_numpy(table.cos)[at]
        io[f"{case}.sin"] = to_numpy(table.sin)[at]
        meta[case] = json.dumps({k: v for k, v in c.items() if k != "positions"})
    return io, meta


def timestep_fixtures(caramel) -> dict:
    t_span, _, _ = caramel._guidance_schedule(16, "cosine125_180")
    ts = [float(t) for t in t_span] + [0.3]
    wide = [0.0, 0.3, 0.75, 1.0]
    emb = lambda hidden, t: to_numpy(
        caramel.FlowEstimator._sin_emb(types.SimpleNamespace(hidden=hidden), t))[0]
    return {
        "t": np.array(ts, dtype=np.float32),
        "embedding.24": np.stack([emb(TOY_CONFIG["flow"]["hidden_size"], t) for t in ts]),
        "t_wide": np.array(wide, dtype=np.float32),
        "embedding.1024": np.stack([emb(1024, t) for t in wide]),
    }


def fsq_fixtures(caramel, engine, model_w) -> tuple:
    mx = caramel.mx
    fsq = engine.model.fsq_layer
    rng = np.random.default_rng(SEED + 11)
    x = 2.0 * rng.standard_normal((6, TOY_CONFIG["backbone"]["hidden_size"]))
    x[-1] *= 40.0
    x = mx.array(x.astype(np.float32))
    levels = mx.tanh(fsq.in_proj(x)) * fsq.scale
    rounded = mx.round(levels)
    y = fsq(x)
    gap = float(mx.max(mx.abs(fsq.out_proj(rounded / fsq.scale) - y)).item())
    assert gap <= 1e-6, gap
    assert np.all(np.abs(to_numpy(levels[-1])) > 8.5), "the large row does not saturate"
    ties = np.array([-4.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 4.5, 0.49999997, 8.5],
                    dtype=np.float32)
    ties_out = to_numpy(mx.round(mx.array(ties)))
    assert np.array_equal(ties_out, np.round(ties)), ties_out
    io = {
        "io.x": to_numpy(x), "io.levels": to_numpy(levels), "io.rounded": to_numpy(rounded),
        "io.y": to_numpy(y), "io.ties.in": ties, "io.ties.out": ties_out,
    }
    for k in ("in_proj.weight", "in_proj.bias", "out_proj.weight", "out_proj.bias"):
        io[k] = model_w[f"fsq_layer.{k}"].values
    return io, {"round_ties": "even", "scale": str(TOY_CONFIG["fsq_scale"])}


def dac_fixtures(caramel, engine, vocoder_w) -> tuple:
    mx = caramel.mx
    rates = TOY_CONFIG["vocoder_rates"]
    rec = dac_record(vocoder_w, rates)
    rng = np.random.default_rng(SEED + 12)
    z = rng.standard_normal((1, FEAT, DAC_FRAMES)).astype(np.float32)
    latents = mx.array(np.ascontiguousarray(z.transpose(0, 2, 1)))
    audio = engine.vocoder.decode(latents)
    gap = float(np.max(np.abs(numpy_dac(rec, rates, z[0]) - audio)))
    assert gap <= 1e-5, f"numpy decoder vs CaramelVocoder: {gap}"
    io = {"io.latents": z, "io.audio": to_numpy(audio)[None, None, :]}
    stream_gaps = {}
    for n in (1, 2, 3):
        state, chunks = {}, []
        for at in range(0, DAC_FRAMES, n * PATCH):
            chunks.append(engine.vocoder.decode(latents[:, at:at + n * PATCH, :], state))
        joined = np.concatenate(chunks)
        assert joined.shape == audio.shape
        stream_gaps[str(n)] = float(np.max(np.abs(joined - audio)))
        io[f"io.stream.{n}"] = to_numpy(joined)[None, None, :]
    io.update(rec)
    meta = {"rates": json.dumps(rates), "dilations": "[1, 3, 9]",
            "numpy_decoder_gap": repr(gap), "stream_gaps": json.dumps(stream_gaps)}
    return io, meta


def flow_general_fixtures(caramel) -> dict:
    mx = caramel.mx
    io = {}
    for name in caramel.SCHEDULES:
        for n in SCHEDULE_STEPS:
            t, w, zero = caramel._guidance_schedule(n, name)
            p = f"schedule.{name}.{n}"
            io[f"{p}.t"] = to_numpy(t)
            io[f"{p}.w"] = to_numpy(w)
            io[f"{p}.dt"] = to_numpy(t[:-1] - t[1:])
            io[f"{p}.zero"] = np.array([zero], dtype=np.int32)
    rng = np.random.default_rng(SEED + 13)
    cases = {"b1": (1, 1.6, 0.1, False), "b2": (2, 1.25, 0.25, False),
             "guided": (1, 1.8, 1.0, True)}
    for case, (b, w, dt, zero_x) in cases.items():
        x = np.zeros((b, PATCH, FEAT)) if zero_x else rng.standard_normal((b, PATCH, FEAT))
        vel = rng.standard_normal((2 * b, PATCH, FEAT))
        x, vel = x.astype(np.float32), vel.astype(np.float32)
        fixed = mx.array(vel)
        stub = types.SimpleNamespace(velocity=lambda *_, v=fixed: v)
        owner = types.SimpleNamespace(model=types.SimpleNamespace(estimator=stub),
                                      _flow_steps={})
        step = caramel.CaramelEngine._get_flow_step(owner, b)
        unused = mx.zeros((1,), dtype=mx.float32)
        out = step(mx.array(x), unused, unused, unused, mx.array(w, dtype=mx.float32),
                   mx.array(dt, dtype=mx.float32))
        p = f"combine.{case}"
        io[f"{p}.x"], io[f"{p}.velocity"] = x, vel
        io[f"{p}.w"] = np.array([w], dtype=np.float32)
        io[f"{p}.dt"] = np.array([dt], dtype=np.float32)
        io[f"{p}.out"] = to_numpy(out)
    return io


def safetensors_header(path: pathlib.Path) -> dict:
    """A safetensors file's header: each tensor's dtype and shape, by name, without its data."""
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    return {k: {"dtype": v["dtype"], "shape": v["shape"]}
            for k, v in sorted(header.items()) if k != "__metadata__"}


def write_release_headers(weights: pathlib.Path) -> None:
    """The release's header snapshot (`caramel-2.headers.json`), from `weights`, its sha256s
    checked; one line per tensor."""
    digests = caramel_ref.check_weights(weights)
    sections = {"source": {"repo": RELEASE, "revision": RELEASE_REVISION, **digests},
                "config.json": json.loads((weights / "config.json").read_text())}
    for name in ("model.safetensors", "vocoder.safetensors", "voices.safetensors"):
        sections[name] = safetensors_header(weights / name)
    lines = ["{"]
    for i, (section, value) in enumerate(sections.items()):
        comma = "," if i + 1 < len(sections) else ""
        if section.endswith(".safetensors"):
            lines.append(f"  {json.dumps(section)}: {{")
            entries = list(value.items())
            for j, (k, v) in enumerate(entries):
                tail = "," if j + 1 < len(entries) else ""
                lines.append(f"    {json.dumps(k)}: {json.dumps(v)}{tail}")
            lines.append("  }" + comma)
        else:
            lines.append(f"  {json.dumps(section)}: {json.dumps(value)}{comma}")
    lines.append("}")
    RELEASE_OUT.mkdir(parents=True, exist_ok=True)
    out = RELEASE_OUT / "caramel-2.headers.json"
    out.write_text("\n".join(lines) + "\n")
    counts = {k: len(v) for k, v in sections.items() if k.endswith(".safetensors")}
    print(f"    {caramel_ref.sha256(out)}  {out.name} {counts}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    caramel_ref.add_arguments(parser)
    parser.add_argument("--work", type=pathlib.Path,
                        help="a scratch directory for the toy under the release's file names")
    parser.add_argument("--release-headers", type=pathlib.Path, metavar="WEIGHTS_DIR",
                        help="write only the release's header snapshot, from its files here")
    args = parser.parse_args()
    if args.release_headers is not None:
        write_release_headers(args.release_headers)
        return
    if args.work is None:
        parser.error("--work is required")
    pins = caramel_ref.check_pins(args.caramel)
    caramel = caramel_ref.load_caramel(args.caramel, "f32")
    mx = caramel.mx
    meta = {**pins, "generator": "validation/tools/gen_voxcpm_toy_fixtures.py",
            "compute": "f32-shim", "device": "cpu", "seed": str(SEED)}

    model_w = {k: Bf16(v) for k, v in draw(model_shapes(TOY_CONFIG), SEED).items()}
    vocoder_w = draw(vocoder_shapes(TOY_CONFIG), SEED + 1)
    voices = toy_voices(TOY_CONFIG, SEED + 2)
    OUT.mkdir(parents=True, exist_ok=True)
    for stale in OUT.iterdir():
        stale.unlink()
    write_json(OUT / "toy.config.json", TOY_CONFIG)
    (OUT / "toy.tokenizer.json").write_text(toy_tokenizer())
    write_safetensors(OUT / "toy.model.safetensors", model_w, meta)
    write_safetensors(OUT / "toy.vocoder.safetensors", vocoder_w, meta)
    write_safetensors(OUT / "toy.voices.safetensors", voices, meta)
    if args.work.exists():
        shutil.rmtree(args.work)
    args.work.mkdir(parents=True)
    for release, toy in (("config.json", "toy.config.json"),
                         ("tokenizer.json", "toy.tokenizer.json"),
                         ("model.safetensors", "toy.model.safetensors"),
                         ("vocoder.safetensors", "toy.vocoder.safetensors"),
                         ("voices.safetensors", "toy.voices.safetensors")):
        shutil.copyfile(OUT / toy, args.work / release)

    engine = caramel.CaramelEngine(args.work)
    caramel_ref.assert_engine_dtype(engine, "f32")
    b = TOY_CONFIG["backbone"]
    checks = caramel_ref.self_check_causal_mask(caramel, SEED + 3, b["num_heads"],
                                                b["num_kv_heads"], b["head_dim"], past=5,
                                                length=7)
    io, facts = {}, {}
    prompts_io, prompts = prompt_fixtures(caramel, engine)
    io.update(prompts_io)
    ctxs = {}
    for name, take in TAKES.items():
        take_io, facts[name], ctxs[name] = run_take(caramel, engine, take)
        io.update({f"{name}.{k}": v for k, v in take_io.items()})
    checks.update(self_check_prefill_steps(caramel, engine, ctxs["take_a"]["ids"],
                                           TAKES["take_a"]["voice"]))
    assert facts["take_a"]["stopped"] and not facts["take_b"]["stopped"], facts
    io.update(flow_fixtures(caramel, engine, ctxs["take_a"]))

    chunks = list(engine.stream(TAKES["take_b"]["text"], TAKES["take_b"]["voice"]))
    io["take_b.stream"] = to_numpy(np.concatenate(chunks))
    io["take_b.stream_chunks"] = np.array([len(c) for c in chunks], dtype=np.int32)
    checks["take_b_stream_vs_whole_gap"] = float(
        np.max(np.abs(io["take_b.stream"] - io["take_b.audio"])))

    batch_io, lengths = batch_fixtures(caramel, engine, TAKES["take_a"],
                                       facts["take_a"]["cap"])
    io.update(batch_io)
    rows = io["batch2.patches.0"]
    take = io["take_a.steps.patches"]
    common = min(len(rows), len(take))
    checks["batch2_row0_vs_take_a_gap"] = float(np.max(np.abs(rows[:common] - take[:common])))

    rope_io, rope_meta = rope_fixtures(caramel)
    toy_rows = engine.model.base_lm._rope.cos.shape[0]
    assert np.array_equal(rope_io["toy.cos"][:toy_rows], to_numpy(engine.model.base_lm._rope.cos))
    write_safetensors(OUT / "rope.safetensors", rope_io, {**meta, **rope_meta})
    write_safetensors(OUT / "timestep.safetensors", timestep_fixtures(caramel), meta)
    fsq_io, fsq_meta = fsq_fixtures(caramel, engine, model_w)
    write_safetensors(OUT / "fsq.safetensors", fsq_io, {**meta, **fsq_meta})
    dac_io, dac_meta = dac_fixtures(caramel, engine, vocoder_w)
    write_safetensors(OUT / "dac.safetensors", dac_io, {**meta, **dac_meta})
    write_safetensors(OUT / "flow.safetensors", flow_general_fixtures(caramel),
                      {**meta, "schedules": json.dumps(list(caramel.SCHEDULES))})

    for k, v in io.items():
        assert v.dtype in (np.float32, np.int32), (k, v.dtype)
    files = {p.name: caramel_ref.sha256(p) for p in sorted(OUT.iterdir())}
    io_meta = {
        **meta,
        "files": json.dumps(files, sort_keys=True),
        "config": json.dumps(TOY_CONFIG),
        "prompts": json.dumps(prompts),
        "take_a": json.dumps(facts["take_a"]),
        "take_b": json.dumps(facts["take_b"]),
        "batch2": json.dumps({"rows": 2, "seeds": [697, 698], "patches": lengths}),
        "self_checks": json.dumps(checks, sort_keys=True),
    }
    write_safetensors(OUT / "toy.io.safetensors", io, io_meta)
    print(json.dumps({"take_a": facts["take_a"], "take_b": facts["take_b"],
                      "batch2_patches": lengths, "self_checks": checks}, indent=1))
    for p in sorted(OUT.iterdir()):
        print(f"    {caramel_ref.sha256(p)}  {p.name} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
