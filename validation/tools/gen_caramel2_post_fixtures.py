#!/usr/bin/env python3
"""Generate the Caramel-2 post-processing fixtures: the DSP of the release's mastering and scorer.

Run once; commit the outputs. Regenerating is not part of CI. The reference runtime (venv, pins,
the `caramel.py` checkout) is `caramel_ref.py`'s; with it set up:

    venv/bin/python -I validation/tools/gen_caramel2_post_fixtures.py --caramel CHECKOUT

The oracles are scipy 1.15.3 and pyloudnorm 0.2.0 themselves, at the parameters `caramel.py`
(`naklecha/caramel-2` f44268e) calls them with. For the filters `caramel.py` is only read: its
pinned sha256 is checked and the lines that name each release design are found in it. For the
loudness normalization it is imported (`caramel_ref.load_caramel`) and its `_master_audio` run,
with `ffmpeg` hidden from the `PATH` (no Opus round trip), to check that this generator's
`limited_normalization` is the release's to the bit (the self-checks below). Everything is
float64 on the CPU and runs in a few seconds. Seeded and deterministic: a regeneration is
byte-identical.

Pinned versions used to produce the committed fixtures (the file's `__metadata__` carries them):
`caramel.py` sha256 d9950fca... (`naklecha/caramel-2` f44268e), mlx 0.32.5 (mlx-cpu), tokenizers
0.22.2, numpy 2.2.6, scipy 1.15.3, soundfile 0.13.1, pyloudnorm 0.2.0, Python 3.12, Linux
x86_64.

Output, `crates/public/bunsen/testdata/iir/filters.safetensors` (bunsen's
`ops::signal::iir` tests read it), all F64 unless marked; metadata: the pins, `generator`,
`seed`, `samples`, and JSON maps `designs` and `peaking` (each case's parameters):

- `{design}.sos` `[n_sections, 6]`: `scipy.signal.butter(order, cutoff, btype, fs=rate,
  output="sos")`, for each design in `DESIGNS`: the release's three (`hp2_72hz_48k`, the
  mastering's high-pass; `bp3_80_3400hz_48k` and `bp3_150_3400hz_48k`, the scorer's bands) and
  low-, high- and band-passes at other orders (1 to 8, odd and even), cut-offs and rates;
- `{peaking}.ba` `[2, 3]`: an RBJ peaking biquad's `b` (row 0) and `a` (row 1), unnormalized
  (`a[0] != 1`), as `_master_audio` writes them: the release's +1 dB at 2.7 kHz, Q 0.8, 48 kHz
  (`peak_2700hz_p1db_q0p8_48k`), and a -6 dB cut at 1 kHz, Q 2, 16 kHz;
- `noise` `[samples]`: seeded Gaussian noise (sigma 0.25); `noise_f32` `[samples]` (F32): the
  same rounded to float32;
- `{design}.noise_out` `[samples]`: `scipy.signal.sosfilt(sos, noise)` (zero initial state);
- `{design}.noise_f32_out` `[samples]`, the scorer's two bands only: `sosfilt(sos, noise_f32)`,
  which scipy computes in float64 (the result type of float64 sections and float32 samples), as
  `_score_candidates` filters its float32 waveforms;
- `{peaking}.noise_out` `[samples]`: `scipy.signal.lfilter(b, a, noise)`;
- `master.hpf_peaking_out` `[samples]`: `_master_audio`'s first two steps on `noise`: the
  high-pass (`sosfilt`) and then the peaking biquad (`lfilter`).

The self-checks, run before anything is written:

- the pinned `caramel.py` names the release's designs: its source holds the `butter` calls and
  the peaking lines (`w`, `a`, `alpha`, `mid`) whose parameters `DESIGNS` and `PEAKING` record;
- the peaking coefficients as `_master_audio` writes them (`alpha = sin(w) / 1.6`) equal the
  RBJ cookbook's at Q 0.8 (`alpha = sin(w) / (2 Q)`), to the bit;
- `limited_normalization` (by `LIMITER`'s settings) after the release's high-pass and peaking
  EQ is `_master_audio` itself, to the bit of its float32 output, on every limiter case it
  masters (peak at least 0.001: all but `silent_16k`); the count is the metadata's
  `release_checked_cases`.

Output, `crates/public/bunsen/testdata/loudness/loudness.safetensors` (bunsen's
`ops::signal::loudness` tests read it), F64 unless marked; metadata: the pins, `generator`,
`seed`, `limiter` (`LIMITER`, the release's settings), `release_checked_cases`, and JSON maps
`meters` (each meter case's rate, channels, samples) and `limiters` (each limiter case's rate,
samples, pass count, per-pass `limited`, `ceiling_scaled`):

- `meter.{case}.samples` `[n]` or `[n, channels]` (F32; the meter reads them as float64):
  seeded noise, one block (`short_16k`), a few blocks at a rate whose block bounds are
  fractional (`short_22k05`), `noise_24k`, clipped at full scale (`clipping_48k`), under the
  absolute gate (`below_gate_16k`), digital silence (`silent_16k`), two channels
  (`stereo_16k`), five (`five_channel_8k`);
- `meter.long_16k.pattern` `[4000]` (F32) and `meter.long_16k.gains` `[48]`: the long case,
  12 s, the pattern scaled by each gain in turn (loud, quiet and silent segments, so both gates
  drop blocks);
- `meter.{case}.integrated` `[1]`: `pyloudnorm.Meter(rate).integrated_loudness(x)` (`-inf`
  for silence and sub-gate input); `meter.{case}.blocks` `[blocks]`: its `blockwise_loudness`;
- `limiter.{case}.samples` `[n]` (F32): `_master_audio`'s input: bursts and clicks limited on
  all three passes (`bursts_48k`, `clicks_16k`, `bursts_44k1`), a click train shorter than a
  block (`short_48k`, measured padded; two passes), unlimited (`tone_16k`; `clipping_16k`, cut
  by about 16 dB), the gain capped at +24 dB (`capped_16k`), below the -55 LUFS floor
  (`below_floor_16k`), silence (`silent_16k`);
- `limiter.{case}.output` `[n]`: `limited_normalization` of the case after the release's
  high-pass and peaking EQ, before `_master_audio`'s float32 cast;
- `limiter.{case}.before` `[1]`, `.gains` `[passes]`, `.afters` `[passes]`: the loudness
  before, and each pass's gain (dB) and loudness after (LUFS).

Output, `crates/public/bunsen/testdata/mastering/caramel.safetensors` (bunsen's Caramel-2
release master, `voxcpm::driver::caramel_release_master`, is held to it), F32; metadata: the
pins, `generator`, `seed`, `ffmpeg` (`hidden`: no Opus round trip), `min_peak` (the release's
0.001), and a JSON map `cases` (each case's rate, samples, whether `_master_audio` masters it,
its pass count and `ceiling_scaled`):

- `master.{case}.samples` `[n]`: `_master_audio`'s input, float32 as the vocoder gives it:
  speech-like takes (a voiced harmonic series under a syllable envelope, breath noise, a 30 Hz
  hum for the high-pass, plosive bursts) at 48 kHz (`speech_48k`), shorter than a gating block
  (`short_48k`) and at 24 kHz (`speech_24k`); a click train limited on every pass
  (`plosives_48k`); a take whose peak is the largest float32 under 0.001 (`near_silent_48k`,
  returned as it is), one whose peak is float32 0.001 (`threshold_48k`, mastered: filtered,
  below the loudness floor), and silence (`silent_48k`);
- `master.{case}.output` `[n]`: `_master_audio(samples, rate)` itself, run with `ffmpeg` hidden
  from the `PATH`: the whole chain less Opus (the high-pass, the presence EQ, the loudness
  normalization under the limiter, the float32 cast), or the input as it is under 0.001.

Its self-check, run before it is written: each mastered case's output is
`limited_normalization` after the release's filters, cast to float32, to the bit; each case
under 0.001 is its input, to the bit.

Output, `crates/public/bunsen/testdata/mastering/caramel_opus.safetensors` (bunsen's release
master with its Opus round trip is held to it, loosely: Opus is lossy and libopus' output
differs between its versions), F32; it needs an `ffmpeg` with libopus on the `PATH`. Metadata:
the pins, `generator`, `seed`, `ffmpeg_version` (`ffmpeg -version`'s first line), `libopus`
(`yes`: `ffmpeg -hide_banner -encoders` lists it), `inputs` (the cases' inputs are
`caramel.safetensors`' `master.{case}.samples`, the same seed's), `min_peak`, and a JSON map
`cases` (each case's rate, samples, the Opus pre-scale, its pass count, `ceiling_scaled`, and
the output's pyloudnorm loudness (measured padded to 0.4 s, as `_master_audio` measures;
`null` under the absolute gate) and peak):

- `opus.{case}.output` `[n]`: `_master_audio(samples, rate)` itself, run with `ffmpeg` on the
  `PATH`: the high-pass, the presence EQ, the Opus round trip (pre-scaled to a 0.8 peak, libopus
  `voip` at 48 kbit/s in 20 ms frames, a variable bitrate, Ogg, decoded by libopus, trimmed to
  the input's length, un-scaled), the loudness normalization under the limiter, the float32
  cast; for the mastered cases `speech_48k`, `short_48k`, `speech_24k`, `plosives_48k`,
  `threshold_48k`;
- `opus.{case}.round_trip` `[n]`, for `speech_48k` and `speech_24k`: the Opus round trip
  alone (after the filters, before the loudness step), cast to float32.

Its self-check: `opus_round_trip` (this generator's copy of the release's two `ffmpeg` calls)
after the release's filters, then `limited_normalization`, cast to float32, is
`_master_audio`'s output, to the bit.

Output, `crates/public/bunsen/testdata/best_of/caramel.safetensors` (bunsen's Caramel-2
best-of-N scorer, `voxcpm::driver::CaramelBestOfScorer`, is held to it); metadata: the pins,
`generator`, `seed`, `sample_rate` (48000, the release's), `voiced_margin` (the smallest
relative distance of a frame's RMS from the voiced threshold, over every scored candidate: a
port's rounding moves no frame across it), and a JSON map `cases`, each case's candidates in
order (`audio`, `latents`, `stopped`), `_score_candidates`' chosen index, the median duration
it measures against, and each candidate's features (`null` for one it does not score: shorter
than four 30 ms windows, or the only candidate):

- `audio.{name}` `[n]` (I16): a candidate's waveform as 16-bit PCM, the scorer's input its
  values over 32768 (float32, exactly): speech-like takes at 48 kHz (a harmonic series under a
  syllable envelope with pauses, over a noise floor), 0.6 s unless named: `clean`, `murmur`
  (a second voice in the pauses), `fry` (a 72 Hz voice, a lag past the fry lag), `breathy`
  (strong breath noise), `long` (0.9 s), `brief` (0.3 s: 40 frames or fewer, so no
  frames are trimmed for the bleed), `hush` (no frame loud enough to be voiced), `too_short`
  (0.1 s: under four windows, not scored);
- `latents.{name}` `[rows, 64]` (F32): a candidate's latents, a row per latent frame:
  `aligned_*` rows along the reference latent under noise, `stray` noise alone, `one_patch`
  four rows (so every row is averaged);
- `reference` `[64]` (F32): the voice's reference latent (`vec`).

Each case is `_score_candidates(candidates, reference, 48000)` itself, called on the
candidates (each `(latents[None], audio / 32768, stopped)`, as `generate` decodes them), its
per-candidate features read from its own frame by a trace hook at the line that compares each
score (nothing of the scorer is copied here). Its self-checks: each recorded score is the
release's weighted sum of the recorded features, and the chosen index is the first best
score's (0 when none is scored).
"""

import argparse
import inspect
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pyloudnorm  # noqa: E402
from scipy import ndimage, signal  # noqa: E402

import caramel_ref  # noqa: E402
from caramel_ref import write_safetensors  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
IIR_OUT = ROOT / "crates/public/bunsen/testdata/iir/filters.safetensors"
LOUDNESS_OUT = ROOT / "crates/public/bunsen/testdata/loudness/loudness.safetensors"
MASTER_OUT = ROOT / "crates/public/bunsen/testdata/mastering/caramel.safetensors"
OPUS_OUT = ROOT / "crates/public/bunsen/testdata/mastering/caramel_opus.safetensors"
BEST_OF_OUT = ROOT / "crates/public/bunsen/testdata/best_of/caramel.safetensors"

SEED = 7020
SAMPLES = 2048

DESIGNS = {
    # The release's: `_master_audio`'s high-pass and `_score_candidates`' two bands.
    "hp2_72hz_48k": (2, [72.0], "highpass", 48000.0),
    "bp3_80_3400hz_48k": (3, [80.0, 3400.0], "bandpass", 48000.0),
    "bp3_150_3400hz_48k": (3, [150.0, 3400.0], "bandpass", 48000.0),
    # Other orders, cut-offs and rates.
    "lp1_1000hz_16k": (1, [1000.0], "lowpass", 16000.0),
    "lp4_3000hz_48k": (4, [3000.0], "lowpass", 48000.0),
    "lp5_7000hz_16k": (5, [7000.0], "lowpass", 16000.0),
    "hp3_300hz_24k": (3, [300.0], "highpass", 24000.0),
    "hp8_50hz_48k": (8, [50.0], "highpass", 48000.0),
    "bp1_300_3000hz_16k": (1, [300.0, 3000.0], "bandpass", 16000.0),
    "bp2_1000_1200hz_48k": (2, [1000.0, 1200.0], "bandpass", 48000.0),
    "bp4_200_5000hz_44k1": (4, [200.0, 5000.0], "bandpass", 44100.0),
    "bp5_100_10000hz_44k1": (5, [100.0, 10000.0], "bandpass", 44100.0),
}
"""Each design: `(order, cut-offs in Hz, scipy btype, sample rate)`."""

RELEASE_DESIGNS = {
    "hp2_72hz_48k": 'signal.butter(2, 72, btype="highpass", fs=rate, output="sos")',
    "bp3_80_3400hz_48k": 'signal.butter(3, [80.0, 3400.0], btype="bandpass", fs=sr, output="sos")',
    "bp3_150_3400hz_48k":
        'signal.butter(3, [150.0, 3400.0], btype="bandpass", fs=sr, output="sos")',
}
"""The release's designs, as `caramel.py`'s source calls them (its rate is 48 kHz)."""

PEAKING = {
    "peak_2700hz_p1db_q0p8_48k": (2700.0, 1.0, 0.8, 48000.0),
    "peak_1000hz_m6db_q2_16k": (1000.0, -6.0, 2.0, 16000.0),
}
"""Each peaking biquad: `(center Hz, gain dB, Q, sample rate)`."""

RELEASE_PEAKING_LINES = [
    "SAMPLE_RATE = 48000",
    "w = 2.0 * math.pi * 2700.0 / rate",
    "a = 10.0 ** (1.0 / 40.0)",
    "alpha = math.sin(w) / 1.6",
    "mid = -2.0 * math.cos(w)",
    "y = signal.lfilter([1.0 + alpha * a, mid, 1.0 - alpha * a],",
    "[1.0 + alpha / a, mid, 1.0 - alpha / a], y)",
]
"""The lines of `caramel.py` that make the release's peaking biquad."""


def peaking_ba(center: float, gain_db: float, q: float, rate: float) -> np.ndarray:
    """The RBJ cookbook's peaking EQ, `[b, a]`, unnormalized, in `_master_audio`'s order of
    operations (`alpha = sin(w) / (2 Q)`)."""
    w = 2.0 * math.pi * center / rate
    a = 10.0 ** (gain_db / 40.0)
    alpha = math.sin(w) / (2.0 * q)
    mid = -2.0 * math.cos(w)
    return np.array([[1.0 + alpha * a, mid, 1.0 - alpha * a],
                     [1.0 + alpha / a, mid, 1.0 - alpha / a]], dtype=np.float64)


def release_peaking_ba(rate: float) -> np.ndarray:
    """`_master_audio`'s peaking biquad, written as its source writes it."""
    w = 2.0 * math.pi * 2700.0 / rate
    a = 10.0 ** (1.0 / 40.0)
    alpha = math.sin(w) / 1.6
    mid = -2.0 * math.cos(w)
    return np.array([[1.0 + alpha * a, mid, 1.0 - alpha * a],
                     [1.0 + alpha / a, mid, 1.0 - alpha / a]], dtype=np.float64)


def self_check_release_source(checkout: pathlib.Path) -> None:
    """The pinned `caramel.py` holds the release's designs as `DESIGNS` and `PEAKING` record
    them, and its peaking arithmetic is the cookbook's at Q 0.8."""
    source = (checkout / "caramel.py").read_text()
    for name, call in RELEASE_DESIGNS.items():
        assert call in source, f"{name}: {call!r} is not in caramel.py"
    for line in RELEASE_PEAKING_LINES:
        assert line in source, f"{line!r} is not in caramel.py"
    release = release_peaking_ba(48000.0)
    cookbook = peaking_ba(*PEAKING["peak_2700hz_p1db_q0p8_48k"])
    assert np.array_equal(release, cookbook), (release, cookbook)


LOUDNESS_SEED = 7021

BLOCK_SECONDS = 0.4
"""pyloudnorm's `Meter` defaults: 0.4 s gating blocks, overlapped by 0.75."""

LIMITER = {
    "target_lufs": -16.0,
    "max_gain_db": 24.0,
    "quiet_floor_lufs": -55.0,
    "max_passes": 3,
    "settle_lu": 0.06,
    "measure_seconds": 0.4,
    "peak_window_seconds": 0.001,
    "ceiling_db": -1.35,
    "hold_width": 45,
    "hold_origin": 10,
    "smoothing_sigma": 4.0,
    "smoothing_truncate": 2.5,
}
"""The release's loudness normalization and limiter settings (`_master_audio`'s), by the field
names of bunsen's `LimitedLoudnessNormalizer` and `SmoothPeakLimiter`."""

LONG_PATTERN_SECONDS = 0.25
LONG_GAINS = [0.3, 0.3, 0.25, 0.0, 0.0, 0.05, 0.3, 0.35, 0.002, 0.002, 0.002, 0.002,
              0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.3, 0.3, 0.0, 0.3,
              0.25, 0.25, 0.25, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.3, 0.32, 0.34, 0.36,
              0.38, 0.4, 0.42, 0.44, 0.03, 0.03, 0.03, 0.03, 0.3, 0.2, 0.1, 0.3]
"""The long case's segment gains: 48 segments of the pattern (12 s), loud, quiet and silent,
so both gates drop blocks."""


def f32_valued(x: np.ndarray) -> np.ndarray:
    """`x` rounded to float32 and widened back: stored as `F32`, read back exactly."""
    return x.astype(np.float32).astype(np.float64)


def loudness_cases(rng: np.random.Generator) -> dict:
    """Each meter case: `(rate, samples)`, samples `[n]` (mono) or `[n, channels]`, float32
    values in float64."""

    def noise(seconds: float, rate: int, sigma: float, channels: int = 0) -> np.ndarray:
        n = int(round(seconds * rate))
        shape = (n, channels) if channels else (n,)
        return f32_valued(sigma * rng.standard_normal(shape))

    return {
        # Exactly one block.
        "short_16k": (16000, noise(0.4, 16000, 0.1)),
        # A few blocks at a rate whose block bounds are not whole numbers of samples.
        "short_22k05": (22050, noise(0.47, 22050, 0.2)),
        "noise_24k": (24000, noise(0.6, 24000, 0.05)),
        # Clipped at full scale: the loudest input.
        "clipping_48k": (48000, f32_valued(np.clip(noise(0.4, 48000, 1.5), -1.0, 1.0))),
        # Every block below the absolute gate, and digital silence: -inf.
        "below_gate_16k": (16000, noise(0.5, 16000, 1e-5)),
        "silent_16k": (16000, np.zeros(8000)),
        "stereo_16k": (16000, noise(0.8, 16000, 0.1, channels=2)),
        # Five channels: the surround pair weighted 1.41.
        "five_channel_8k": (8000, noise(0.5, 8000, 0.1, channels=5)),
    }


def long_case(rng: np.random.Generator) -> tuple:
    """The long case: `(rate, pattern, gains, samples)`, the samples the pattern scaled by
    each gain in turn (rebuilt exactly from the pattern and gains by the reader)."""
    rate = 16000
    pattern = f32_valued(rng.standard_normal(int(LONG_PATTERN_SECONDS * rate)))
    gains = np.array(LONG_GAINS, dtype=np.float64)
    samples = np.concatenate([g * pattern for g in gains])
    return rate, pattern, gains, samples


def limiter_cases(rng: np.random.Generator) -> dict:
    """Each limiter case: `(rate, samples)`, mono float32 values in float64, the input of
    `_master_audio` (before its high-pass and peaking EQ)."""

    def noise(n: int, sigma: float) -> np.ndarray:
        return sigma * rng.standard_normal(n)

    def bursts(rate: int, seconds: float, every: int, length: int) -> np.ndarray:
        n = int(round(seconds * rate))
        x = noise(n, 0.003)
        for k in range(0, n, every):
            x[k:k + length] += noise(len(x[k:k + length]), 0.5)
        return x

    def clicks(rate: int, seconds: float, every: int) -> np.ndarray:
        n = int(round(seconds * rate))
        x = noise(n, 0.01)
        x[::every] = 0.9
        return x

    t16 = np.arange(4800) / 16000
    return {k: (rate, f32_valued(x)) for k, (rate, x) in {
        # Limited on every pass, the loudness still short of the target: three passes.
        "bursts_48k": (48000, bursts(48000, 0.3, 2400, 30)),
        "clicks_16k": (16000, clicks(16000, 0.3, 1600)),
        "bursts_44k1": (44100, bursts(44100, 0.25, 2205, 25)),
        # Shorter than a gating block: measured padded with zeros.
        "short_48k": (48000, clicks(48000, 0.1, 1200)),
        # Not limited: one pass at the full gain (a cut, for the clipped input).
        "tone_16k": (16000, 0.02 * np.sin(2 * np.pi * 440.0 * t16)),
        "clipping_16k": (16000, np.clip(noise(4800, 1.5), -1.0, 1.0)),
        # The gain capped at `max_gain_db`; below the quiet floor (no gain); silence.
        "capped_16k": (16000, noise(4800, 0.003)),
        "below_floor_16k": (16000, noise(4800, 0.001)),
        "silent_16k": (16000, np.zeros(3200)),
    }.items()}


def integrated_loudness(x: np.ndarray, rate: int) -> tuple:
    """pyloudnorm's integrated loudness and its per-block loudness (`blockwise_loudness`)."""
    meter = pyloudnorm.Meter(rate)
    lufs = float(meter.integrated_loudness(x))
    return lufs, np.array(meter.blockwise_loudness, dtype=np.float64)


def release_master_input(x: np.ndarray, rate: int) -> np.ndarray:
    """`_master_audio`'s first two steps on `x`: the high-pass and the peaking EQ (the
    limiter's input when there is no Opus round trip)."""
    sos = signal.butter(2, 72, btype="highpass", fs=rate, output="sos")
    ba = release_peaking_ba(float(rate))
    return signal.lfilter(ba[0], ba[1], signal.sosfilt(sos, x))


def limited_normalization(y: np.ndarray, rate: int, s: dict = LIMITER) -> dict:
    """The release's loudness normalization and smooth peak limiter on `y`, by `LIMITER`'s
    settings: the self-check holds it to `_master_audio` itself. Returns the output (float64)
    and the trace: the loudness before, each pass's gain and loudness after, whether each
    pass limited, and whether the final ceiling scaled the output."""
    meter = pyloudnorm.Meter(rate)
    measured = round(rate * s["measure_seconds"])

    def loudness(z: np.ndarray) -> float:
        padded = np.pad(z, (0, max(0, measured - len(z))))
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(meter.integrated_loudness(padded))

    target, max_gain = s["target_lufs"], s["max_gain_db"]
    before = loudness(y)
    usable = bool(np.isfinite(before) and before > s["quiet_floor_lufs"])
    gain = min(max_gain, target - before) if usable else 0.0
    window = int(rate * s["peak_window_seconds"])
    assert window == rate // 1000, (rate, window)
    peaks = np.maximum.reduceat(np.abs(y), np.arange(0, len(y), window))
    ceiling = 10.0 ** (s["ceiling_db"] / 20.0)
    gains, afters, limited = [], [], []
    for _ in range(s["max_passes"]):
        gains.append(gain)
        factor = 10.0 ** (gain / 20.0)
        trim = np.minimum(0.0, 20.0 * np.log10(ceiling / np.maximum(peaks * factor, 1e-9)))
        limited.append(bool(trim.min() < 0.0))
        if limited[-1]:
            held = ndimage.minimum_filter1d(trim, s["hold_width"], origin=s["hold_origin"],
                                            mode="nearest")
            smooth = ndimage.gaussian_filter1d(held, s["smoothing_sigma"],
                                               truncate=s["smoothing_truncate"], mode="nearest")
            envelope = np.interp(np.arange(len(y)) / window, np.arange(len(smooth)), smooth)
            out = y * (10.0 ** ((gain + envelope) / 20.0))
        else:
            out = y * factor
        after = loudness(out)
        afters.append(after)
        if not np.isfinite(after) or not usable or gain >= max_gain or target - after < s["settle_lu"]:
            break
        gain = min(max_gain, gain + target - after)
    peak = float(np.max(np.abs(out)))
    scaled = peak > ceiling
    if scaled:
        out = out * (ceiling / peak)
    return {"output": out, "before": before, "gains": gains, "afters": afters,
            "limited": limited, "ceiling_scaled": scaled}


def self_check_limiter_is_release(checkout: pathlib.Path, cases: dict) -> int:
    """`limited_normalization` after the release's filters is `_master_audio` itself, to the
    bit of its float32 output, with `ffmpeg` hidden (no Opus round trip), on every limiter
    case loud enough for `_master_audio` to master (its peak at least 0.001). Returns how many
    cases were checked."""
    caramel = caramel_ref.load_caramel(checkout, "f32")
    assert not pathlib.Path("/opt/homebrew/bin/ffmpeg").exists()
    path = os.environ.get("PATH")
    os.environ["PATH"] = ""
    try:
        checked = 0
        for name, (rate, x) in cases.items():
            if np.max(np.abs(x)) < 0.001:
                continue
            release = caramel._master_audio(x, rate)
            mirror = limited_normalization(release_master_input(x, rate), rate)["output"]
            assert release.dtype == np.float32
            assert np.array_equal(release, mirror.astype(np.float32)), name
            checked += 1
    finally:
        os.environ["PATH"] = path
    return checked


def write_loudness_fixture(pins: dict, checkout: pathlib.Path) -> None:
    """`testdata/loudness/loudness.safetensors`."""
    rng = np.random.default_rng(LOUDNESS_SEED)
    tensors, meters = {}, {}
    for name, (rate, x) in loudness_cases(rng).items():
        lufs, blocks = integrated_loudness(x, rate)
        tensors[f"meter.{name}.samples"] = x.astype(np.float32)
        tensors[f"meter.{name}.integrated"] = np.array([lufs])
        tensors[f"meter.{name}.blocks"] = blocks
        meters[name] = {"sample_rate": rate, "channels": 1 if x.ndim == 1 else x.shape[1],
                        "samples": x.shape[0]}
        print("meter", name, rate, x.shape, lufs)
    rate, pattern, gains, x = long_case(rng)
    lufs, blocks = integrated_loudness(x, rate)
    tensors["meter.long_16k.pattern"] = pattern.astype(np.float32)
    tensors["meter.long_16k.gains"] = gains
    tensors["meter.long_16k.integrated"] = np.array([lufs])
    tensors["meter.long_16k.blocks"] = blocks
    meters["long_16k"] = {"sample_rate": rate, "channels": 1, "samples": x.shape[0]}
    print("meter long_16k", rate, x.shape, lufs)

    limits = limiter_cases(rng)
    checked = self_check_limiter_is_release(checkout, limits)
    limiters = {}
    for name, (rate, x) in limits.items():
        run = limited_normalization(release_master_input(x, rate), rate)
        tensors[f"limiter.{name}.samples"] = x.astype(np.float32)
        tensors[f"limiter.{name}.output"] = run["output"]
        tensors[f"limiter.{name}.gains"] = np.array(run["gains"])
        tensors[f"limiter.{name}.afters"] = np.array(run["afters"])
        tensors[f"limiter.{name}.before"] = np.array([run["before"]])
        limiters[name] = {"sample_rate": rate, "samples": x.shape[0],
                          "passes": len(run["gains"]), "limited": run["limited"],
                          "ceiling_scaled": run["ceiling_scaled"]}
        print("limiter", name, limiters[name])

    meta = {
        **pins,
        "generator": "validation/tools/gen_caramel2_post_fixtures.py",
        "seed": str(LOUDNESS_SEED),
        "limiter": json.dumps(LIMITER, sort_keys=True, allow_nan=False),
        "meters": json.dumps(meters, sort_keys=True, allow_nan=False),
        "limiters": json.dumps(limiters, sort_keys=True, allow_nan=False),
        "release_checked_cases": str(checked),
    }
    write_safetensors(LOUDNESS_OUT, tensors, meta)
    print(LOUDNESS_OUT, LOUDNESS_OUT.stat().st_size, "bytes,", len(tensors), "tensors,",
          checked, "limiter cases bit-equal to _master_audio")


MASTER_SEED = 7022

MASTER_MIN_PEAK = 0.001
"""`_master_audio` returns a take whose peak is under this as it is."""


def master_cases(rng: np.random.Generator) -> dict:
    """Each whole-chain case: `(rate, samples)`, mono float32, `_master_audio`'s input."""

    def speech_like(rate: int, seconds: float) -> np.ndarray:
        n = int(round(seconds * rate))
        t = np.arange(n) / rate
        f0 = 170.0 + 25.0 * np.sin(2.0 * np.pi * 3.0 * t)
        phase = 2.0 * np.pi * np.cumsum(f0) / rate
        voiced = sum(np.sin(k * phase) / k for k in range(1, 12))
        syllables = np.clip(np.sin(2.0 * np.pi * 4.0 * t), 0.0, None) ** 2
        x = 0.05 * voiced * syllables + 0.004 * rng.standard_normal(n)
        x += 0.05 * np.sin(2.0 * np.pi * 30.0 * t)
        burst = rate // 500
        for k in range(rate // 10, n, rate // 5):
            x[k:k + burst] += 0.3 * rng.standard_normal(len(x[k:k + burst]))
        return x

    def plosives(rate: int, seconds: float, every: int) -> np.ndarray:
        n = int(round(seconds * rate))
        x = 0.01 * rng.standard_normal(n)
        x[::every] = 0.9
        return x

    def peaked(rate: int, seconds: float, peak: np.float32) -> np.ndarray:
        n = int(round(seconds * rate))
        x = 0.5 * float(peak) * np.sin(2.0 * np.pi * 220.0 * np.arange(n) / rate)
        x[n // 3] = float(peak)
        return x

    below = np.nextafter(np.float32(MASTER_MIN_PEAK), np.float32(0.0))
    at = np.float32(MASTER_MIN_PEAK)
    assert float(below) < MASTER_MIN_PEAK <= float(at), (below, at)
    return {k: (rate, x.astype(np.float32)) for k, (rate, x) in {
        "speech_48k": (48000, speech_like(48000, 0.3)),
        "short_48k": (48000, speech_like(48000, 0.1)),
        "speech_24k": (24000, speech_like(24000, 0.3)),
        "plosives_48k": (48000, plosives(48000, 0.2, 1200)),
        "near_silent_48k": (48000, peaked(48000, 0.05, below)),
        "threshold_48k": (48000, peaked(48000, 0.05, at)),
        "silent_48k": (48000, np.zeros(2400)),
    }.items()}


def write_master_fixture(pins: dict, checkout: pathlib.Path) -> None:
    """`testdata/mastering/caramel.safetensors`: `_master_audio` whole, `ffmpeg` hidden."""
    caramel = caramel_ref.load_caramel(checkout, "f32")
    assert not pathlib.Path("/opt/homebrew/bin/ffmpeg").exists()
    rng = np.random.default_rng(MASTER_SEED)
    tensors, cases = {}, {}
    path = os.environ.get("PATH")
    os.environ["PATH"] = ""
    try:
        assert shutil.which("ffmpeg") is None
        for name, (rate, x) in master_cases(rng).items():
            assert x.dtype == np.float32
            release = caramel._master_audio(x, rate)
            assert release.dtype == np.float32 and release.shape == x.shape, name
            mastered = bool(np.max(np.abs(x)) >= MASTER_MIN_PEAK)
            entry = {"sample_rate": rate, "samples": int(x.shape[0]), "mastered": mastered}
            if mastered:
                run = limited_normalization(release_master_input(x, rate), rate)
                assert np.array_equal(release, run["output"].astype(np.float32)), name
                entry.update(passes=len(run["gains"]), limited=run["limited"],
                             ceiling_scaled=run["ceiling_scaled"])
            else:
                assert np.array_equal(release, x), name
            tensors[f"master.{name}.samples"] = x
            tensors[f"master.{name}.output"] = release
            cases[name] = entry
            print("master", name, entry)
    finally:
        os.environ["PATH"] = path
    meta = {
        **pins,
        "generator": "validation/tools/gen_caramel2_post_fixtures.py",
        "seed": str(MASTER_SEED),
        "ffmpeg": "hidden",
        "min_peak": str(MASTER_MIN_PEAK),
        "cases": json.dumps(cases, sort_keys=True, allow_nan=False),
    }
    write_safetensors(MASTER_OUT, tensors, meta)
    print(MASTER_OUT, MASTER_OUT.stat().st_size, "bytes,", len(tensors), "tensors")


OPUS_CASES = ["speech_48k", "short_48k", "speech_24k", "plosives_48k", "threshold_48k"]
"""The mastered cases the Opus fixture runs `_master_audio` on with `ffmpeg` present."""

OPUS_ROUND_TRIP_CASES = ["speech_48k", "speech_24k"]
"""The cases whose Opus round trip alone the Opus fixture also records."""


def opus_round_trip(y: np.ndarray, rate: int, ffmpeg: str) -> tuple:
    """`_master_audio`'s Opus round trip on `y` (after its filters), by `ffmpeg`: its pre-scale
    and its two `ffmpeg` calls, as the release writes them. Returns `(y, scale)`."""
    scale = min(1.0, 0.80 / max(float(np.max(np.abs(y))), 1e-9))
    fmt = ["-f", "f32le", "-ar", str(rate), "-ac", "1"]
    ff = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"]
    enc = subprocess.check_output(
        ff + fmt + ["-i", "-", "-c:a", "libopus", "-application", "voip", "-b:a", "48k",
                    "-frame_duration", "20", "-vbr", "on", "-f", "ogg", "-"],
        input=(y * scale).astype("<f4").tobytes(),
    )
    dec = subprocess.check_output(ff + ["-f", "ogg", "-c:a", "libopus", "-i", "-"] + fmt + ["-"],
                                  input=enc)
    out = np.frombuffer(dec, "<f4").astype(np.float64)
    assert len(out) >= len(y), (len(out), len(y))
    return out[:len(y)] / scale, scale


def ffmpeg_with_libopus() -> tuple:
    """The `ffmpeg` on the `PATH`, `ffmpeg -version`'s first line; asserts it lists libopus."""
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg, "the Opus fixture needs an ffmpeg on the PATH"
    version = subprocess.check_output([ffmpeg, "-version"], text=True).splitlines()[0]
    encoders = subprocess.check_output([ffmpeg, "-hide_banner", "-encoders"], text=True)
    assert any(line.split()[1:2] == ["libopus"] for line in encoders.splitlines()), encoders
    return ffmpeg, version


def write_opus_master_fixture(pins: dict, checkout: pathlib.Path) -> None:
    """`testdata/mastering/caramel_opus.safetensors`: `_master_audio` whole, `ffmpeg` present."""
    caramel = caramel_ref.load_caramel(checkout, "f32")
    ffmpeg, version = ffmpeg_with_libopus()
    all_cases = master_cases(np.random.default_rng(MASTER_SEED))
    tensors, cases = {}, {}
    for name in OPUS_CASES:
        rate, x = all_cases[name]
        release = caramel._master_audio(x, rate)
        assert release.dtype == np.float32 and release.shape == x.shape, name
        y, scale = opus_round_trip(release_master_input(x, rate), rate, ffmpeg)
        run = limited_normalization(y, rate)
        assert np.array_equal(release, run["output"].astype(np.float32)), name
        measured = round(rate * LIMITER["measure_seconds"])
        padded = np.pad(release.astype(np.float64), (0, max(0, measured - len(release))))
        with np.errstate(divide="ignore", invalid="ignore"):
            lufs = float(pyloudnorm.Meter(rate).integrated_loudness(padded))
        entry = {"sample_rate": rate, "samples": int(x.shape[0]), "prescale": scale,
                 "passes": len(run["gains"]), "ceiling_scaled": run["ceiling_scaled"],
                 "lufs": lufs if np.isfinite(lufs) else None,
                 "peak": float(np.max(np.abs(release)))}
        tensors[f"opus.{name}.output"] = release
        if name in OPUS_ROUND_TRIP_CASES:
            tensors[f"opus.{name}.round_trip"] = y.astype(np.float32)
        cases[name] = entry
        print("opus", name, entry)
    meta = {
        **pins,
        "generator": "validation/tools/gen_caramel2_post_fixtures.py",
        "seed": str(MASTER_SEED),
        "ffmpeg_version": version,
        "libopus": "yes",
        "inputs": "mastering/caramel.safetensors master.{case}.samples",
        "min_peak": str(MASTER_MIN_PEAK),
        "cases": json.dumps(cases, sort_keys=True, allow_nan=False),
    }
    write_safetensors(OPUS_OUT, tensors, meta)
    print(OPUS_OUT, OPUS_OUT.stat().st_size, "bytes,", len(tensors), "tensors")


def write_iir_fixture(pins: dict) -> None:
    """`testdata/iir/filters.safetensors`."""
    rng = np.random.default_rng(SEED)
    noise = 0.25 * rng.standard_normal(SAMPLES)
    noise_f32 = noise.astype(np.float32)
    tensors = {"noise": noise, "noise_f32": noise_f32}

    designs = {}
    for name, (order, cutoff, btype, rate) in DESIGNS.items():
        wn = cutoff[0] if len(cutoff) == 1 else cutoff
        sos = signal.butter(order, wn, btype=btype, fs=rate, output="sos")
        assert sos.dtype == np.float64 and np.all(sos[:, 3] == 1.0)
        tensors[f"{name}.sos"] = sos
        tensors[f"{name}.noise_out"] = signal.sosfilt(sos, noise)
        if name.startswith("bp3_") and name.endswith("_48k"):
            out = signal.sosfilt(sos, noise_f32)
            assert out.dtype == np.float64
            tensors[f"{name}.noise_f32_out"] = out
        designs[name] = {"order": order, "cutoff_hz": cutoff, "btype": btype,
                         "sample_rate": rate, "sections": int(sos.shape[0])}
        print(name, sos.shape)

    peaking = {}
    for name, (center, gain_db, q, rate) in PEAKING.items():
        ba = peaking_ba(center, gain_db, q, rate)
        tensors[f"{name}.ba"] = ba
        tensors[f"{name}.noise_out"] = signal.lfilter(ba[0], ba[1], noise)
        peaking[name] = {"center_hz": center, "gain_db": gain_db, "q": q, "sample_rate": rate}

    hp = tensors["hp2_72hz_48k.sos"]
    peak = tensors["peak_2700hz_p1db_q0p8_48k.ba"]
    tensors["master.hpf_peaking_out"] = signal.lfilter(peak[0], peak[1],
                                                       signal.sosfilt(hp, noise))

    meta = {
        **pins,
        "generator": "validation/tools/gen_caramel2_post_fixtures.py",
        "seed": str(SEED),
        "samples": str(SAMPLES),
        "designs": json.dumps(designs, sort_keys=True),
        "peaking": json.dumps(peaking, sort_keys=True),
    }
    write_safetensors(IIR_OUT, tensors, meta)
    print(IIR_OUT, IIR_OUT.stat().st_size, "bytes,", len(tensors), "tensors")


BEST_OF_SEED = 7024

BEST_OF_RATE = 48000
"""The release's sample rate, which `_score_candidates`' windows, lags and bands are set for."""

LATENT_DIM = 64
"""Caramel-2's latent width (`feat_dim`)."""

SCORE_WEIGHTS = {"hnr": 2.6, "fry_frac": -2.2, "bleed_pen": -3.5, "sim": 1.6, "dur_dev": -2.2,
                 "stop_pen": -1.0}
"""`_score_candidates`' score: the weighted sum of these features (the self-check holds each
recorded score to it)."""

FEATURES = ("dur", "hnr", "fry_frac", "bleed", "bleed_pen", "sim", "dur_dev", "stop_pen",
            "score")
"""The features read from `_score_candidates`' frame for each candidate it scores."""

BEST_OF_CASES = {
    # The four kinds of flaw against a clean take, all stopped: the clean take wins.
    "flaws": [("clean", "aligned_a", True), ("murmur", "aligned_b", True),
              ("fry", "aligned_c", True), ("breathy", "aligned_d", True)],
    # Duration consensus: two takes of one length, a long and a brief one.
    "consensus": [("long", "aligned_a", True), ("clean", "aligned_b", True),
                  ("clean", "aligned_c", True), ("brief", "one_patch", True)],
    # The stop penalty: the cleanest take was cut by the cap.
    "stops": [("clean", "aligned_a", False), ("breathy", "aligned_b", True),
              ("murmur", "aligned_c", True)],
    # No take stopped: the median duration is every take's.
    "unstopped": [("clean", "aligned_a", False), ("long", "aligned_b", False),
                  ("fry", "aligned_c", False)],
    # Speaker match decides between one waveform's two latents.
    "speaker": [("clean", "stray", True), ("clean", "aligned_a", True)],
    # A take too short to score, one with no voiced frame, one with no frames trimmed.
    "skips": [("too_short", "aligned_a", True), ("hush", "aligned_b", True),
              ("brief", "aligned_c", True)],
    # Nothing scored: the first.
    "all_short": [("too_short", "aligned_a", True), ("too_short", "aligned_b", False)],
    # One candidate: the first, unscored.
    "single": [("fry", "aligned_a", True)],
}
"""Each case's candidates: `(audio, latents, stopped)`."""


def best_of_audio(rng: np.random.Generator) -> dict:
    """Each candidate waveform, by name: 16-bit PCM (int16) at 48 kHz."""
    rate = BEST_OF_RATE

    def voice(t: np.ndarray, f0: float) -> np.ndarray:
        contour = f0 * (1.0 + 0.06 * np.sin(2.0 * np.pi * 2.3 * t))
        phase = 2.0 * np.pi * np.cumsum(contour) / rate
        harmonics = [k for k in range(1, 40) if k * f0 < 6000.0]
        offsets = rng.uniform(0.0, 2.0 * np.pi, len(harmonics))
        v = sum(np.sin(k * phase + o) / k for k, o in zip(harmonics, offsets))
        return v / np.max(np.abs(v))

    def take(seconds: float, f0: float, level: float = 0.12, floor: float = 0.002,
             breath: float = 0.0, murmur: float = 0.0) -> np.ndarray:
        n = int(round(seconds * rate))
        t = np.arange(n) / rate
        envelope = (np.clip(np.sin(2.0 * np.pi * 5.0 * t + 0.4) - 0.3, 0.0, None) / 0.7) ** 0.7
        x = level * voice(t, f0) * envelope
        x += breath * rng.standard_normal(n) * (0.25 + envelope)
        x += floor * rng.standard_normal(n)
        if murmur:
            x += murmur * voice(t, 233.0) * (envelope == 0.0)
        return x

    def pcm(x: np.ndarray) -> np.ndarray:
        return np.clip(np.round(x * 32768.0), -32768, 32767).astype(np.int16)

    return {name: pcm(x) for name, x in {
        "clean": take(0.6, 165.0),
        "murmur": take(0.6, 165.0, murmur=0.03),
        "fry": take(0.6, 72.0),
        "breathy": take(0.6, 165.0, breath=0.05),
        "long": take(0.9, 180.0),
        "brief": take(0.3, 160.0),
        "hush": take(0.45, 165.0, level=0.004, floor=0.0005),
        "too_short": take(0.1, 165.0),
    }.items()}


def best_of_latents(rng: np.random.Generator, reference: np.ndarray) -> dict:
    """Each candidate's latents, by name: float32 `[rows, 64]`."""
    unit = reference / np.linalg.norm(reference)

    def aligned(rows: int, along: float) -> np.ndarray:
        scale = rng.uniform(0.5, 1.5, (rows, 1))
        return (along * scale * unit + rng.standard_normal((rows, LATENT_DIM))).astype(np.float32)

    return {
        "aligned_a": aligned(12, 3.0),
        "aligned_b": aligned(12, 2.6),
        "aligned_c": aligned(16, 3.4),
        "aligned_d": aligned(12, 2.8),
        "stray": rng.standard_normal((12, LATENT_DIM)).astype(np.float32),
        "one_patch": aligned(4, 3.0),
    }


def traced_score_candidates(caramel, candidates: list, reference: np.ndarray) -> tuple:
    """`_score_candidates(candidates, reference, 48000)` and, for each candidate it scores, its
    `FEATURES` and the voiced threshold's smallest relative margin, read from the scorer's own
    frame at the line that compares the candidate's score (a trace hook)."""
    scorer = caramel._score_candidates
    lines, first = inspect.getsourcelines(scorer)
    marks = [first + i for i, line in enumerate(lines) if "if score > best_score:" in line]
    assert len(marks) == 1, marks
    records, medians = {}, []

    def local(frame, event, arg):
        if event == "line" and frame.f_lineno == marks[0]:
            values = frame.f_locals
            record = {k: float(values[k]) for k in FEATURES}
            frms = values["frms"].astype(np.float64)
            threshold = max(0.012, 0.25 * float(values["p90"]))
            record["voiced_margin"] = float(np.min(np.abs(frms - threshold)) / threshold)
            records[int(values["idx"])] = record
            medians.append(float(values["med_dur"]))
        return local

    def tracer(frame, event, arg):
        return local if frame.f_code is scorer.__code__ else None

    sys.settrace(tracer)
    try:
        chosen = scorer(candidates, reference, BEST_OF_RATE)
    finally:
        sys.settrace(None)
    return int(chosen), records, (medians[0] if medians else None)


def write_best_of_fixture(pins: dict, checkout: pathlib.Path) -> None:
    """`testdata/best_of/caramel.safetensors`: `_score_candidates` over fixed candidates."""
    caramel = caramel_ref.load_caramel(checkout, "f32")
    rng = np.random.default_rng(BEST_OF_SEED)
    reference = rng.standard_normal(LATENT_DIM).astype(np.float32)
    audio = best_of_audio(rng)
    latents = best_of_latents(rng, reference)
    tensors = {"reference": reference}
    tensors.update({f"audio.{k}": v for k, v in audio.items()})
    tensors.update({f"latents.{k}": v for k, v in latents.items()})
    cases, margin = {}, math.inf
    for name, spec in BEST_OF_CASES.items():
        candidates = [(latents[l][None], audio[a].astype(np.float32) / np.float32(32768.0), s)
                      for a, l, s in spec]
        assert all(c[1].dtype == np.float32 for c in candidates)
        chosen, records, median = traced_score_candidates(caramel, candidates, reference)
        features = []
        for i in range(len(spec)):
            record = records.get(i)
            if record is not None:
                total = sum(w * record[k] for k, w in SCORE_WEIGHTS.items())
                assert abs(total - record["score"]) <= 1e-12 * max(1.0, abs(total)), (name, i)
                margin = min(margin, record.pop("voiced_margin"))
            features.append(record)
        scores = [f["score"] if f else -math.inf for f in features]
        best = max(range(len(scores)), key=lambda i: (scores[i], -i))
        assert chosen == (best if scores[best] > -1e9 else 0), (name, chosen, scores)
        cases[name] = {"candidates": [{"audio": a, "latents": l, "stopped": s} for a, l, s in spec],
                       "chosen": chosen, "median_duration": median, "features": features}
        print("best_of", name, "chosen", chosen,
              [None if f is None else round(f["score"], 4) for f in features])
    assert margin > 1e-3, margin
    meta = {
        **pins,
        "generator": "validation/tools/gen_caramel2_post_fixtures.py",
        "seed": str(BEST_OF_SEED),
        "sample_rate": str(BEST_OF_RATE),
        "voiced_margin": repr(margin),
        "cases": json.dumps(cases, sort_keys=True, allow_nan=False),
    }
    write_safetensors(BEST_OF_OUT, tensors, meta)
    print(BEST_OF_OUT, BEST_OF_OUT.stat().st_size, "bytes,", len(tensors), "tensors; voiced margin",
          margin)


FIXTURES = ("iir", "loudness", "master", "opus", "best_of")
"""The fixtures, by `--fixture` name, in the order they are written."""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    caramel_ref.add_arguments(parser)
    parser.add_argument("--fixture", choices=FIXTURES, action="append",
                        help="write only this fixture (repeatable; default: all)")
    args = parser.parse_args()
    pins = caramel_ref.check_pins(args.caramel)
    self_check_release_source(args.caramel)
    chosen = args.fixture or FIXTURES
    if "iir" in chosen:
        write_iir_fixture(pins)
    if "loudness" in chosen:
        write_loudness_fixture(pins, args.caramel)
    if "master" in chosen:
        write_master_fixture(pins, args.caramel)
    if "opus" in chosen:
        write_opus_master_fixture(pins, args.caramel)
    if "best_of" in chosen:
        write_best_of_fixture(pins, args.caramel)


if __name__ == "__main__":
    main()
