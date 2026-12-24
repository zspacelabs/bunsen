#!/usr/bin/env python3
"""Generate the Caramel validation fixtures: caramel.py on each release's own weights.

Run once per row and compute dtype; commit the outputs. Regenerating is not part of CI. The
reference runtime (venv, pins, the `caramel.py` checkout) is `caramel_ref.py`'s; with it set up
and a release's files (`config.json`, `tokenizer.json`, `model.safetensors`,
`vocoder.safetensors`, `voices.safetensors`) in `WEIGHTS_DIR`:

    venv/bin/python -I validation/tools/gen_caramel2_fixtures.py --caramel CHECKOUT \\
        --weights WEIGHTS_DIR --dtype f32 [--row ROW]
    venv/bin/python -I validation/tools/gen_caramel2_fixtures.py --caramel CHECKOUT \\
        --weights WEIGHTS_DIR --dtype bf16 [--row ROW]

`--row` (`ROWS`) names the release: `caramel-2` (the default; `naklecha/caramel-2` @
c9d3330b), `caramel-2-hindi-marathi` (`pratos/caramel-2-hindi-marathi` @ c5620396) or
`caramel-2-tr` (`ekremcet/caramel-2-tr` @ 30fe0705), each with its weights' sha256s pinned.
The fine-tunes run on the same pinned `caramel.py`: their model, sampler and vocoder code is
Caramel-2's (Caramel-2 TR's own `caramel.py` differs in its voice names, which the generator
sets as `caramel.py`'s `VOICES`, and a Turkish number normalizer, the identity on its takes'
texts). Each writes its reference files alone; the prompts and the vocoder are Caramel-2's
(the fine-tunes ship its `tokenizer.json` and `vocoder.safetensors` byte for byte).

The invocations are apart, so any can be redone alone. `--dtype f32` runs the release's
bf16-stored weights in f32 behind `caramel_ref`'s f32 shim; `--dtype bf16` runs them as the
release does. All run on the CPU (`mlx[cpu]`), single-threaded, measured on an x86_64
machine: `caramel-2` 962 s (16 minutes) for `f32`, about 57 s a 16-step patch, and 447 s (7.5
minutes) for `bf16`; `caramel-2-hindi-marathi` 1144 s and 550 s (its Devanagari prompts are
longer); `caramel-2-tr` 919 s and 476 s; peak RSS 8.9 GB and 3.6 GB.

Pinned versions used to produce the committed fixtures (every file's `__metadata__` carries
them, with the weights' sha256s): `caramel.py` sha256 d9950fca... (`naklecha/caramel-2`
f44268e), mlx 0.32.5 (mlx-cpu), tokenizers 0.22.2, numpy 2.2.6, scipy 1.15.3, soundfile
0.13.1, pyloudnorm 0.2.0, Python 3.12, Linux x86_64.

What runs: two takes, each a voice's prefill and its first
`STEPS` (8) patches through the release's own prefill and compiled step functions, every step
recorded; one take's patch 1 solved again at 7 steps, and its velocity at three steps; the
local encoder on fixed patches; the time tables; and, with `--dtype f32` only, the vocoder on
take A's patches, whole and as `CaramelEngine.stream` decodes, 2 patches a chunk (the release's
vocoder is f32 whatever the model's dtype). The bf16 checks hold bunsen's bf16 to these bf16
outputs; the f32 checks bunsen's f32 to the f32 ones.

The takes (`TAKES`): take A is the female voice (a 61-position prefix), the `happy` tone, 16
flow steps, `cosine125_180`, seed 697 (`generate`'s settings, best of 1); take B the male
voice (36 positions), no tone, 7 steps, seed 697 (`stream`'s settings). A fine-tune's takes
are the same settings over its own texts and voices (`row_takes`): Caramel-2 Hindi + Marathi's
take A in Hindi, take B in Marathi, in Caramel-2's voices; Caramel-2 TR's in Turkish, take A in
`caramel-2-tr-female-2` (44 positions), take B in `caramel-2-tr-male` (43). No take reaches
its stop in 8 patches; its stop logits are recorded at each.

The self-checks, run before anything is written (their gaps in each file's metadata
`self_checks`):

- MLX's `"causal"` mask with keys past the queries equals the explicit bottom-right-aligned
  additive mask, and differs from the top-left one (`caramel_ref.self_check_causal_mask`);
- each take's prefill, rerun through the modules, gives the `lm_h` and `res_h` the release's
  `_prepare_prefix` gave; each step's modules give the compiled step's quantized `lm_h` (in
  f32 within `1e-5`; in bf16, where the compiled and the eager kernels round apart, the gap is
  recorded) and its stop;
- the generator's take loop is the release's: `CaramelEngine._patches` for the same request
  yields the same first `RELEASE_CHECK_PATCHES` (2) patches, bitwise;
- every parameter and voice prefix is in the run's dtype, the vocoder f32
  (`caramel_ref.assert_engine_dtype`).

Outputs, under `validation/models/tts-model-validation/testdata/voxcpm/voxcpm/` (each file's
metadata: the pins, the weights' sha256s, `generator`, `row`, `weights` (the source),
`compute` (`f32-shim` or `bf16`), `device` `cpu`, and for a row of its own voice names
`voices`; JSON where structured). A float tensor of the bf16 run is stored `BF16` where
its values are bfloat16's (the release's bf16 outputs, exactly), else `F32`. A large tensor is
kept as a summary, `{name}.sums` (F64 `[3]`: its sum, absolute sum and sum of squares),
`{name}.sample` (every `{name}.stride`-th value, flattened; the stride odd, I32 `[1]`) and
`{name}.shape` (I32):

`caramel-2.prompts.safetensors` (with `--dtype f32`, `caramel-2` alone)
    `{case}.ids` (I32): `CaramelTokenizer.encode` of the case's prompt text, then the audio
    start (101), as `_prepare_prefix` builds it (checked against the text the release's
    `_prepare_prefix` hands its tokenizer); metadata `prompts`, each case's text, tone and
    prompt text: plain text, punctuation and digits, whitespace runs, a release tone, a
    free-text tone, each pause tag (`<p:200>`, `<p:500>`, `<p:900>`), a tag alone, a tone with
    a tag, and an undeclared `<p:300>` (ordinary text).
`{row}.reference.safetensors` (`--dtype f32`), `{row}.reference_bf16.safetensors`
    (`--dtype bf16`), each row's
    Metadata `takes` (each take's voice, tone, text, prompt text, steps, schedule, seed, voice
    prefix length, `prefix_len`, `cap`, `cache_len`, `zero`, the patches recorded, the smallest
    distance of a level from a rounding boundary, the smallest stop margin), `steps`,
    `self_checks`. Per take `{take}`:
    - `ids` (I32); `noise` `[STEPS, 1, 4, 64]` (the first rows of the take's `[cap, 1, 4, 64]`
      noise, as the release draws it; the rest is never read);
    - `prefill.base_hidden`, `prefill.residual_hidden` (summaries of `[1, n, 2048]`, the text
      positions; `base_hidden` normed);
    - `steps.lm_h`, `steps.res_h` `[STEPS + 1, 2048]` (before step `i`; the last after the
      final step; row 0 is the prefill's last position, `lm_h` unquantized there and
      quantized after every step); `steps.mu` `[STEPS, 2, 1024]`; `steps.stop_logits`
      `[STEPS, 2]` (from the pre-step `lm_h`); `steps.stop` (I32 `[STEPS]`); `steps.levels`
      `[STEPS, 512]` (FSQ's pre-round `tanh(in_proj(x)) * 9` of the step's base output);
      `steps.patches` `[STEPS, 4, 64]`.
    The components, at take A's patch 1:
    - `flow.mu` `[1, 2, 1024]`, `flow.cond` `[1, 4, 64]` (take A's patch 0), `flow.noise`
      `[1, 4, 64]` (its noise row 1);
    - `flow16.trajectory` `[15, 1, 4, 64]`, `flow7.trajectory` `[6, 1, 4, 64]`: the state after
      each evaluated step of the release's compiled flow step, at 16 and 7 steps
      (`cosine125_180`); `flow16`'s last row is take A's patch 1;
    - `velocity.j` (I32 `[3]`: evaluated steps 1, 8, 15 of 16), `velocity.x` `[3, 1, 4, 64]`
      (the solve's state there), `velocity.out` `[3, 2, 4, 64]` (`FlowEstimator.velocity`,
      the conditional row, then the unconditional one);
    - `time_table.16` `[16, 1024]`, `time_table.7` `[7, 1024]`: `FlowEstimator.time_table`
      over `cosine125_180`'s times;
    - `local_encoder.input` `[1, 3, 4, 64]` (seeded, `SEED`), `local_encoder.output`
      `[1, 3, 1024]`: `PatchEncoder` on them;
    - `schedule.{name}.{n}.{t,w,dt}` (F32; `t` `[n + 1]`, `w` and `dt` `[n]`) and `.zero` (I32
      `[1]`): `_guidance_schedule` for the four presets at n = 7, 10, 16.
`caramel-2.vocoder.safetensors` (`--dtype f32`, `caramel-2` alone)
    `latents` `[32, 64]` (take A's 8 f32 patches, joined); `audio.*` (`CaramelVocoder.decode`,
    whole) and `stream.*` (decoded 2 patches a chunk with its carried state, joined, as
    `CaramelEngine.stream` does; `stream.chunks`, I32, the chunks' lengths), each `stats` (F64
    `[4]`: samples, sum, absolute sum, RMS), `sample` (every `SAMPLE_STRIDE`-th sample),
    `windows` `[4, 256]` at `window_starts` (I32); metadata `stream_vs_whole_gap` (the
    release's own stream against its whole decode).

Output sha256s of the committed files (the generator prints them):

    7863621009541d57e0683961ebc82f7c3dda11256203dca276f912e0b80e5c53  caramel-2.prompts.safetensors
    bc19bf10df899fbc7a208e4cca92a616e74c4073f7c4a38a057d3f34f2d47312  caramel-2.reference.safetensors
    82742c18ddb014a3e75edcc5358be98880d6f9508419d1e1ff5f6c6e6b904a35  caramel-2.reference_bf16.safetensors
    d9861813f52ca4d17c3929ba432e8fa34845afea65761e42e3c74fa099cf554c  caramel-2.vocoder.safetensors
    f7fe2011293fb568de3097e733fcf2fa5583a93bb47ed773d2e157d9b93e76cc  caramel-2-hindi-marathi.reference.safetensors
    07188286fed9bf4e7908307d13ae78810b919cacea9f3c77bfd1a271bd006061  caramel-2-hindi-marathi.reference_bf16.safetensors
    fd5cbcffdb8f6d743a6527525bbf409aea9d32bf28b88d330f55d7a93d3c5f72  caramel-2-tr.reference.safetensors
    b7b7b6541cde9e31844d32881fa328c2967a69c7e73587a8787b9c8e2fad5767  caramel-2-tr.reference_bf16.safetensors
"""

import argparse
import itertools
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import caramel_ref  # noqa: E402
from caramel_ref import Bf16, to_numpy, write_safetensors  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "validation/models/tts-model-validation/testdata/voxcpm/voxcpm"

TAKES = {
    "take_a": dict(text=("Hello! This is Caramel, reading a short sentence for the validation "
                         "suite."),
                   voice="caramel-2-female", style="happy", steps=16, schedule="cosine125_180",
                   seed=697),
    "take_b": dict(text="The quick brown fox jumps over the lazy dog.", voice="caramel-2-male",
                   style="normal", steps=7, schedule="cosine125_180", seed=697),
}
"""Caramel-2's takes: take A at `generate`'s settings, take B at `stream`'s."""


def row_takes(take_a: str, voice_a: str, take_b: str, voice_b: str) -> dict:
    """`TAKES`' settings with other texts and voices."""
    return {
        "take_a": {**TAKES["take_a"], "text": take_a, "voice": voice_a},
        "take_b": {**TAKES["take_b"], "text": take_b, "voice": voice_b},
    }


TR_VOICES = ("caramel-2-tr-female-2", "caramel-2-tr-male", "caramel-2-tr-narrator",
             "caramel-2-tr-assistant-m")
"""`ekremcet/caramel-2-tr`'s voices, as its own `caramel.py` names them (`VOICES`; the first its
default)."""

ROWS = {
    "caramel-2": dict(
        source="naklecha/caramel-2 @ c9d3330b", weights=caramel_ref.WEIGHTS_SHA256,
        voices=None, takes=TAKES, prompts=True, vocoder=True),
    "caramel-2-hindi-marathi": dict(
        source="pratos/caramel-2-hindi-marathi @ c5620396",
        weights={
            "model.safetensors":
                "4670dbedd079a5f95cc2da289bcd54f159dd868b40a5ac5fd347d736010749e0",
            "vocoder.safetensors":
                "ca9f684d651c06ce388a091300afac81675102c10a11b39f4454adc721fe1e73",
            "voices.safetensors":
                "61a060946b2863a5208794cdb61225f3fcf097d6a8cb8bcc7c8f1a0391a8769e",
        },
        voices=None,
        takes=row_takes(
            "नमस्ते! यह कैरामेल है, जो जाँच के लिए एक छोटा वाक्य पढ़ रहा है।", "caramel-2-female",
            "नमस्कार, आज हवा खूप छान आहे आणि आपण बाहेर फिरायला जाऊया.", "caramel-2-male"),
        prompts=False, vocoder=False),
    "caramel-2-tr": dict(
        source="ekremcet/caramel-2-tr @ 30fe0705",
        weights={
            "model.safetensors":
                "2316d184eab314d032ab5119d774ae25f45b5ec4c1625be350c00806bba845c2",
            "vocoder.safetensors":
                "ca9f684d651c06ce388a091300afac81675102c10a11b39f4454adc721fe1e73",
            "voices.safetensors":
                "3dfa02860557ee46e45e78d23bde437d6ac048d7ac0a3cd0f73ee683587a097e",
        },
        voices=TR_VOICES,
        takes=row_takes(
            "Merhaba! Bu Caramel, doğrulama için kısa bir cümle okuyor.", TR_VOICES[0],
            "Hızlı kahverengi tilki tembel köpeğin üzerinden atlar.", TR_VOICES[1]),
        prompts=False, vocoder=False),
}
"""The rows the generator writes fixtures for: each one's weights' source and pinned sha256s;
the voices it has, when not the release's (`caramel.py`'s `VOICES`, set to them before the
engine loads); its takes; whether it writes the prompts and the vocoder fixtures (Caramel-2's
alone: the fine-tunes' tokenizer and vocoder are Caramel-2's, byte for byte)."""

SEED = 7012
"""The seed of the local encoder's fixed patches."""

STEPS = 8
"""The patches recorded of each take: teacher-forced and free-run checks both read them."""

RELEASE_CHECK_PATCHES = 2
"""The patches of each take checked bitwise against `CaramelEngine._patches`."""

PROMPTS = {
    "plain": ("The quick brown fox jumps over the lazy dog.", None),
    "punctuation": ("It's 3:45 pm - isn't it? \"Yes,\" she said; 12,500 people (roughly).", None),
    "whitespace": ("  The quick \n\t brown fox   jumps.  ", None),
    "tone_release": ("Hello there, how are you today?", "happy"),
    "tone_free": ("Hello there, how are you today?", "speaking slowly, in a low and gentle voice"),
    "pauses": ("Wait <p:200> for it<p:500>. Now<p:900>go!", None),
    "tag_alone": ("<p:500>", None),
    "tone_pause": ("Hello<p:200>world", "serious"),
    "undeclared": ("Hello <p:300> world.", None),
}
"""Prompt cases: (text, tone); a tone is a release name (`STYLES`) or free text."""

SCHEDULE_STEPS = (7, 10, 16)
VELOCITY_STEPS = (1, 8, 15)
SUMMARY_SAMPLES = 4096
SAMPLE_STRIDE = 31
WINDOW = 256
WINDOWS = 4


class Encoded(Exception):
    """Raised by `Recorder` once the release's `_prepare_prefix` has handed it its text."""


class Recorder:
    """Wraps a `CaramelTokenizer`, keeping what `encode` was last given; with `stop`, raises
    `Encoded` there instead of encoding (the release's prefill is not run)."""

    def __init__(self, tokenizer, stop: bool = False):
        self.inner = tokenizer
        self.stop = stop
        self.last = None

    def encode(self, text):
        self.last = text
        if self.stop:
            raise Encoded()
        return self.inner.encode(text)


def prompt_text(caramel, text: str, tone) -> str:
    """The text `_prepare_prefix` tokenizes, `({tone}){text}` or the text alone; `tone` a
    release name (`STYLES`), free text, or None."""
    tone = "" if tone is None else caramel.STYLES.get(tone, tone)
    return f"({tone}){text}" if tone else text


def release_prompt_text(caramel, engine, text: str, tone) -> str:
    """The text the release's own `_prepare_prefix` hands its tokenizer for `text` and `tone`
    (a free-text tone through a `STYLES` entry of its own), its prefill not run."""
    style = tone or "normal"
    if style not in caramel.STYLES:
        style = "fixture_free"
        caramel.STYLES[style] = tone
    recorder = Recorder(engine.tokenizer, stop=True)
    engine.tokenizer = recorder
    try:
        engine._prepare_prefix(text, caramel.VOICES[1], style, "cosine125_180")
    except Encoded:
        pass
    finally:
        engine.tokenizer = recorder.inner
        caramel.STYLES.pop("fixture_free", None)
    return recorder.last


def pack(x, dtype: str):
    """`x` (float32) as a tensor to write: `Bf16` in a bf16 run where its values are
    bfloat16's, else float32."""
    x = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if dtype == "bf16":
        b = Bf16(x)
        if np.array_equal(b.values, x):
            return b
    return x


def summary(io: dict, name: str, x: np.ndarray, dtype: str) -> None:
    """`x`'s summary under `name`: its sums (F64), its strided sample, the stride, its shape."""
    flat = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    wide = flat.astype(np.float64)
    stride = max(1, flat.size // SUMMARY_SAMPLES) | 1
    io[f"{name}.sums"] = np.array([wide.sum(), np.abs(wide).sum(), (wide * wide).sum()])
    io[f"{name}.sample"] = pack(flat[::stride], dtype)
    io[f"{name}.stride"] = np.array([stride], dtype=np.int32)
    io[f"{name}.shape"] = np.array(x.shape, dtype=np.int32)


def run_take(caramel, engine, take: dict, dtype: str) -> tuple:
    """A take's prefill and first `STEPS` patches through the release's prefill and compiled
    step functions, every step recorded."""
    mx, nn = caramel.mx, caramel.nn
    m = engine.model
    text, voice, style = take["text"], take["voice"], take["style"]
    steps, schedule, seed = take["steps"], take["schedule"], take["seed"]
    recorder = Recorder(engine.tokenizer)
    engine.tokenizer = recorder
    lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len = engine._prepare_prefix(
        text, voice, style, schedule)
    engine.tokenizer = recorder.inner
    assert recorder.last == prompt_text(caramel, text, style), recorder.last
    ids = recorder.inner.encode(recorder.last) + [caramel.AUDIO_START_ID]
    mx.random.seed(int(seed))
    dts, ws, t_embs, zero = engine._get_schedule(steps, schedule)
    flow_step = engine._get_flow_step(1)
    ar_step = engine._get_ar_step(cache_len, 1)
    noise = mx.random.normal((cap, 1, engine.patch_size, engine.feat_dim), dtype=mx.bfloat16)
    mx.eval(lm_h, res_h, prefix_cond, noise, *caches)
    assert cap >= STEPS, cap

    v = engine.voices[voice]
    t0 = int(v["bk"].shape[3])
    nb = len(m.base_lm.layers)
    tok = mx.array(np.array(ids, dtype=np.int32)[None, :])
    enc_out, _ = m.base_lm(m.base_lm.embed_tokens(tok), causal=True,
                           past_kvs=(v["bk"], v["bv"]), pos_offset=t0)
    res_in = m.fusion_concat_proj(mx.concatenate([enc_out, mx.zeros_like(enc_out)], axis=-1))
    res_out, _ = m.residual_lm(res_in, causal=True, past_kvs=(v["rk"], v["rv"]),
                               pos_offset=t0)
    mx.eval(enc_out, res_out)
    assert mx.array_equal(enc_out[:, -1, :], lm_h) and mx.array_equal(res_out[:, -1, :], res_h)
    io = {"ids": np.array(ids, dtype=np.int32), "noise": pack(to_numpy(noise[:STEPS]), dtype)}
    summary(io, "prefill.base_hidden", to_numpy(enc_out), dtype)
    summary(io, "prefill.residual_hidden", to_numpy(res_out), dtype)

    rec = {k: [] for k in ("lm_h", "res_h", "mu", "stop_logits", "stop", "levels", "patches")}
    flows, compiled_gaps, stop_agree = {}, [], True
    for i in range(STEPS):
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
        mx.eval(pred, *trajectory)
        flows[i] = dict(x0=noise[i], mu=mu, both_mu=both_mu, both_cond=both_cond,
                        cond=prefix_cond, trajectory=trajectory)

        # The AR step's intermediates through the model's own modules, in the step's order
        # and with its mask dtype; checked against the compiled step's outputs below.
        stop_logits = m.stop_head(nn.silu(m.stop_proj(lm_h)))
        emb = m.enc_to_lm_proj(m.feat_encoder(pred[:, None, :, :]))
        pos = mx.array(prefix_len + i, dtype=mx.int32)
        mask = mx.where(mx.arange(cache_len, dtype=mx.int32) <= pos,
                        mx.array(0.0, dtype=mx.bfloat16),
                        mx.array(-1e9, dtype=mx.bfloat16))[None, None, None, :]
        base_out, _, _ = m.base_lm.step(emb, list(caches[:nb]), list(caches[nb:2 * nb]), pos,
                                        mask)
        levels = mx.tanh(m.fsq_layer.in_proj(base_out)) * m.fsq_layer.scale
        nlm_q = m.fsq_layer(base_out)
        mx.eval(stop_logits, levels, nlm_q)

        rec["lm_h"].append(to_numpy(lm_h[0]))
        rec["res_h"].append(to_numpy(res_h[0]))
        rec["mu"].append(to_numpy(mu[0]))
        out = ar_step(lm_h, pred, pos, *caches)
        stop, lm_h, res_h, caches = out[0], out[1], out[2], out[3:]
        prefix_cond = pred
        mx.eval(stop, lm_h, res_h, *caches)
        eager_stop = int(mx.argmax(stop_logits, axis=-1)[0].item())
        stop_agree = stop_agree and int(stop[0].item()) == eager_stop
        gap = float(mx.max(mx.abs(nlm_q[:, 0, :] - lm_h)).item())
        compiled_gaps.append(gap)
        if dtype == "f32":
            assert int(stop[0].item()) == eager_stop, f"step {i}: compiled vs eager stop"
            assert gap <= 1e-5, f"step {i}: compiled lm_h vs modules: {gap}"
        rec["stop_logits"].append(to_numpy(stop_logits[0]))
        rec["stop"].append(int(stop[0].item()))
        rec["levels"].append(to_numpy(levels[0, 0]))
        rec["patches"].append(to_numpy(pred[0]))
        print(f"  {voice} patch {i}: stop {rec['stop'][-1]}, {time.time() - T0:.0f} s",
              flush=True)
    rec["lm_h"].append(to_numpy(lm_h[0]))
    rec["res_h"].append(to_numpy(res_h[0]))

    released = list(itertools.islice(engine._patches(text, voice, seed, steps, style, schedule),
                                     RELEASE_CHECK_PATCHES))
    for k, patch in enumerate(released):
        assert np.array_equal(to_numpy(patch[0]), rec["patches"][k]), \
            f"{voice}: the take loop is not the release's at patch {k}"
    for k, values in rec.items():
        if k == "stop":
            io[f"steps.{k}"] = np.array(values, dtype=np.int32)
        else:
            io[f"steps.{k}"] = pack(np.stack(values), dtype)
    levels = np.stack(rec["levels"])
    logits = np.stack(rec["stop_logits"])
    facts = dict(text=text, voice=voice, tone=style, prompt_text=recorder.last, steps=steps,
                 schedule=schedule, seed=seed, voice_prefix_len=t0, prefix_len=prefix_len,
                 cap=cap, cache_len=cache_len, zero=zero, patches=STEPS,
                 min_level_to_boundary=float(np.min(np.abs(levels - np.floor(levels) - 0.5))),
                 min_stop_margin=float(np.min(np.abs(logits[:, 1] - logits[:, 0]))))
    checks = {"compiled_lm_h_gap": max(compiled_gaps), "compiled_stop_agrees": stop_agree}
    ctx = dict(flows=flows, t_embs=t_embs, zero=zero, patches=rec["patches"])
    return io, facts, ctx, checks


def component_fixtures(caramel, engine, ctx, dtype: str) -> dict:
    """Take A's patch 1: its solve at 16 and 7 steps and the velocity at three steps; the
    time tables; the local encoder on fixed patches; the schedules."""
    mx = caramel.mx
    est = engine.model.estimator
    f = ctx["flows"][1]
    io = {
        "flow.mu": pack(to_numpy(f["mu"]), dtype),
        "flow.cond": pack(to_numpy(f["cond"]), dtype),
        "flow.noise": pack(to_numpy(f["x0"]), dtype),
        "flow16.trajectory": pack(np.stack([to_numpy(x) for x in f["trajectory"]]), dtype),
    }
    assert np.array_equal(to_numpy(f["trajectory"][-1])[0], ctx["patches"][1])
    dts, ws, t_embs, zero = engine._get_schedule(7, "cosine125_180")
    flow_step = engine._get_flow_step(1)
    x, trajectory = f["x0"], []
    for j in range(zero, 7):
        x = flow_step(x, f["both_mu"], t_embs[j], f["both_cond"], ws[j], dts[j])
        trajectory.append(to_numpy(x))
    io["flow7.trajectory"] = pack(np.stack(trajectory), dtype)
    xs, outs = [], []
    for j in VELOCITY_STEPS:
        x = f["x0"] if j == ctx["zero"] else f["trajectory"][j - ctx["zero"] - 1]
        xs.append(to_numpy(x))
        outs.append(to_numpy(est.velocity(x, f["both_mu"], ctx["t_embs"][j], f["both_cond"])))
    io["velocity.j"] = np.array(VELOCITY_STEPS, dtype=np.int32)
    io["velocity.x"] = pack(np.stack(xs), dtype)
    io["velocity.out"] = pack(np.stack(outs), dtype)
    for steps in (16, 7):
        _, _, table, _ = engine._get_schedule(steps, "cosine125_180")
        io[f"time_table.{steps}"] = pack(to_numpy(table)[:, 0, 0, :], dtype)
    rng = np.random.default_rng(SEED)
    patches = rng.standard_normal((1, 3, engine.patch_size, engine.feat_dim)).astype(np.float32)
    patches = mx.array(patches).astype(mx.bfloat16)
    io["local_encoder.input"] = pack(to_numpy(patches), dtype)
    io["local_encoder.output"] = pack(to_numpy(engine.model.feat_encoder(patches)), dtype)
    for name in caramel.SCHEDULES:
        for n in SCHEDULE_STEPS:
            t, w, zero = caramel._guidance_schedule(n, name)
            p = f"schedule.{name}.{n}"
            io[f"{p}.t"] = to_numpy(t)
            io[f"{p}.w"] = to_numpy(w)
            io[f"{p}.dt"] = to_numpy(t[:-1] - t[1:])
            io[f"{p}.zero"] = np.array([zero], dtype=np.int32)
    return io


def prompt_fixtures(caramel, engine) -> tuple:
    io, facts = {}, {}
    for case, (text, tone) in PROMPTS.items():
        full = prompt_text(caramel, text, tone)
        assert release_prompt_text(caramel, engine, text, tone) == full, case
        io[f"{case}.ids"] = np.array(engine.tokenizer.encode(full) + [caramel.AUDIO_START_ID],
                                     dtype=np.int32)
        facts[case] = dict(text=text, tone=tone, prompt_text=full)
    return io, facts


def audio_summary(io: dict, name: str, audio: np.ndarray, starts) -> None:
    a = audio.astype(np.float64)
    io[f"{name}.stats"] = np.array([a.size, a.sum(), np.abs(a).sum(), np.sqrt(np.mean(a * a))])
    io[f"{name}.sample"] = np.ascontiguousarray(audio[::SAMPLE_STRIDE], dtype=np.float32)
    io[f"{name}.window_starts"] = np.array(starts, dtype=np.int32)
    io[f"{name}.windows"] = np.stack([audio[s:s + WINDOW] for s in starts]).astype(np.float32)


def vocoder_fixtures(caramel, engine, patches) -> tuple:
    mx = caramel.mx
    latents = np.concatenate(patches, axis=0)
    z = mx.array(latents[None])
    audio = engine.vocoder.decode(z)
    chunk = 2 * engine.patch_size
    state, chunks = {}, []
    for at in range(0, latents.shape[0], chunk):
        chunks.append(engine.vocoder.decode(z[:, at:at + chunk, :], state))
    stream = np.concatenate(chunks)
    assert stream.shape == audio.shape, (stream.shape, audio.shape)
    n = audio.size
    # Windows at the start, at a chunk joint, mid-take and at the end.
    joint = len(chunks[0])
    starts = [0, joint - WINDOW // 2, n // 2 + 7, n - WINDOW]
    assert len(starts) == WINDOWS
    io = {"latents": np.ascontiguousarray(latents, dtype=np.float32),
          "stream.chunks": np.array([len(c) for c in chunks], dtype=np.int32)}
    audio_summary(io, "audio", audio, starts)
    audio_summary(io, "stream", stream, starts)
    gap = float(np.max(np.abs(stream - audio)))
    return io, {"stream_vs_whole_gap": repr(gap), "sample_stride": str(SAMPLE_STRIDE),
                "chunk_latents": str(chunk)}


def main() -> None:
    global T0
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    caramel_ref.add_arguments(parser)
    parser.add_argument("--weights", type=pathlib.Path, required=True,
                        help="the release's files (config, tokenizer, model, vocoder, voices)")
    parser.add_argument("--dtype", choices=caramel_ref.DTYPES, required=True,
                        help="the compute dtype: f32 (behind the shim) or bf16 (the release's)")
    parser.add_argument("--row", choices=sorted(ROWS), default="caramel-2",
                        help="the row the fixtures are for")
    args = parser.parse_args()
    T0 = time.time()
    row = ROWS[args.row]
    pins = caramel_ref.check_pins(args.caramel)
    pins.update(caramel_ref.check_weights(args.weights, row["weights"]))
    caramel = caramel_ref.load_caramel(args.caramel, args.dtype)
    compute = "f32-shim" if args.dtype == "f32" else "bf16"
    meta = {**pins, "generator": "validation/tools/gen_caramel2_fixtures.py", "row": args.row,
            "weights": row["source"], "compute": compute, "device": "cpu"}
    if row["voices"] is not None:
        caramel.VOICES = row["voices"]
        meta["voices"] = json.dumps(row["voices"])

    engine = caramel.CaramelEngine(args.weights)
    caramel_ref.assert_engine_dtype(engine, args.dtype)
    assert tuple(engine.voices) == tuple(caramel.VOICES), \
        f"the release's voices: {tuple(engine.voices)}, not {caramel.VOICES}"
    b = engine.cfg["backbone"]
    checks = caramel_ref.self_check_causal_mask(caramel, SEED + 1, b["num_heads"],
                                                b["num_kv_heads"], b["head_dim"], past=5,
                                                length=7)
    print(f"loaded and checked in {time.time() - T0:.0f} s", flush=True)
    outputs = {}
    if args.dtype == "f32" and row["prompts"]:
        prompts_io, prompts = prompt_fixtures(caramel, engine)
        outputs[f"{args.row}.prompts.safetensors"] = (prompts_io, {
            **meta, "prompts": json.dumps(prompts)})

    io, facts, ctxs = {}, {}, {}
    for name, take in row["takes"].items():
        take_io, facts[name], ctxs[name], take_checks = run_take(caramel, engine, take,
                                                                 args.dtype)
        io.update({f"{name}.{k}": v for k, v in take_io.items()})
        checks.update({f"{name}_{k}": v for k, v in take_checks.items()})
    io.update(component_fixtures(caramel, engine, ctxs["take_a"], args.dtype))
    reference = "reference" if args.dtype == "f32" else "reference_bf16"
    outputs[f"{args.row}.{reference}.safetensors"] = (io, {
        **meta, "steps": str(STEPS), "takes": json.dumps(facts),
        "self_checks": json.dumps(checks, sort_keys=True)})

    if args.dtype == "f32" and row["vocoder"]:
        voc_io, voc_meta = vocoder_fixtures(caramel, engine, ctxs["take_a"]["patches"])
        outputs[f"{args.row}.vocoder.safetensors"] = (voc_io, {**meta, **voc_meta})

    for name, (tensors, metadata) in outputs.items():
        write_safetensors(OUT / name, tensors, metadata)
    print(json.dumps({"takes": facts, "self_checks": checks}, indent=1))
    for name in sorted(outputs):
        p = OUT / name
        print(f"    {caramel_ref.sha256(p)}  {p.name} ({p.stat().st_size} bytes)")
    print(f"done in {time.time() - T0:.0f} s")


T0 = 0.0

if __name__ == "__main__":
    main()
