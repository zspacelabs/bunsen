#!/usr/bin/env python3
"""Generate the Caramel-2 post-processing fixtures: the DSP of the release's mastering and scorer.

Run once; commit the outputs. Regenerating is not part of CI. The reference runtime (venv, pins,
the `caramel.py` checkout) is `caramel_ref.py`'s; with it set up:

    venv/bin/python -I validation/tools/gen_caramel2_post_fixtures.py --caramel CHECKOUT

The oracle is scipy 1.15.3 itself, at the parameters `caramel.py` (`naklecha/caramel-2` f44268e)
calls it with; `caramel.py` is not imported, only read: its pinned sha256 is checked and the
lines that name each release design are found in it (the self-check below). Everything is
float64 on the CPU and runs in well under a second. Seeded and deterministic: a regeneration is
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
  RBJ cookbook's at Q 0.8 (`alpha = sin(w) / (2 Q)`), to the bit.
"""

import argparse
import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402

import caramel_ref  # noqa: E402
from caramel_ref import write_safetensors  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "crates/public/bunsen/testdata/iir/filters.safetensors"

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    caramel_ref.add_arguments(parser)
    args = parser.parse_args()
    pins = caramel_ref.check_pins(args.caramel)
    self_check_release_source(args.caramel)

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
    write_safetensors(OUT, tensors, meta)
    print(OUT, OUT.stat().st_size, "bytes,", len(tensors), "tensors")


if __name__ == "__main__":
    main()
