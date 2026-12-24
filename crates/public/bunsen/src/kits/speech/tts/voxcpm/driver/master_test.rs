//! # The release master against `_master_audio`
//!
//! [`caramel_release_master`] against two fixtures written once by
//! `validation/tools/gen_caramel2_post_fixtures.py`; nothing here runs
//! Python.
//!
//! `testdata/mastering/caramel.safetensors`: caramel.py's own
//! `_master_audio`, run with `ffmpeg` hidden from its `PATH` (no Opus round
//! trip), over speech-like takes at 48 and 24 kHz, a take shorter than a
//! gating block, a click train the limiter holds down, a take just under the
//! release's 0.001 peak (returned as it is), one at it, and silence. The
//! master less its Opus step is held to it to the bit, and so is the whole
//! master wherever the Opus step cannot run (without the `ffmpeg` feature,
//! or with no `ffmpeg` on the `PATH`), which says so in a note.
//!
//! `testdata/mastering/caramel_opus.safetensors`: `_master_audio` with an
//! `ffmpeg` (with libopus) on its `PATH`, over the mastered cases. With the
//! `ffmpeg` feature and an `ffmpeg` here, the whole master is held to it
//! loosely: Opus is lossy, and libopus' output differs between its versions.

use alloc::collections::BTreeMap;
use std::{
    fs,
    path::PathBuf,
};

use safetensors::{
    Dtype,
    SafeTensorError,
    SafeTensors,
};

use super::*;
use crate::{
    kits::speech::tts::driver::{
        OpusRoundTrip,
        TtsAudioStage,
        TtsAudioStep,
    },
    support::testing::testdata,
};
#[cfg(feature = "ffmpeg")]
use crate::{
    kits::{
        images::support::frames::FfmpegFrames,
        speech::tts::driver::TtsAudioStepOutput,
    },
    ops::signal::loudness::Bs1770LoudnessMeter,
};

/// The most a mastered sample may stray from the release's, relative to the
/// largest sample of its output: room for another platform's `sin`, `cos`,
/// `pow`, `log10` and `exp`, a last bit of `f32` either way. Measured
/// (2026-12-23, `x86_64` Linux): 0 (bit-equal) for every case.
const OUTPUT_REL: f64 = 1e-6;

/// The most the release master's output, with its Opus round trip, may
/// stray from the release's: the RMS of the difference over the RMS of the
/// release's output. Opus keeps no waveform to the sample (libopus' `voip`
/// mode does not even keep its timing to the sample), and a libopus of
/// another version encodes differently, so the bound is loose; it is still
/// under what a master that skipped the round trip strays. Measured
/// (2026-12-23, `x86_64` Linux, the fixture's `ffmpeg`): 0, bit-equal. For
/// scale, on `speech_48k` and `speech_24k`: the encoder's input rounded to
/// `f32` first strays 0.22 and 0.08; 64 kbit/s instead of 48, 0.35 and 0.32;
/// no round trip at all, 0.78 and 0.77.
#[cfg(feature = "ffmpeg")]
const OPUS_OUTPUT_RMS: f64 = 0.5;

/// The most the Opus round trip alone may stray from the release's, as
/// [`OPUS_OUTPUT_RMS`] measures it. Measured (as there): 2.6e-8 (the
/// fixture's `f32` rounding). For scale: the encoder's input rounded to `f32`
/// strays 0.19 and 0.04; the codec's own change to its input is 0.71 and
/// 0.68.
#[cfg(feature = "ffmpeg")]
const OPUS_ROUND_TRIP_RMS: f64 = 0.5;

/// The most the loudness of a take mastered with the Opus round trip may
/// stray from the release's, in LU. Measured (as for [`OPUS_OUTPUT_RMS`]):
/// 0. For scale: the encoder's input rounded to `f32` moves it by up to
/// 0.15 LU, 64 kbit/s by up to 0.12; no round trip at all by 0.59 and 0.79.
#[cfg(feature = "ffmpeg")]
const OPUS_LUFS: f64 = 0.5;

/// The most the peak of a take mastered with the Opus round trip may stray
/// from the release's, relative to it (and it stays under the limiter's
/// ceiling). Measured (as for [`OPUS_OUTPUT_RMS`]): 0; the loud takes' peaks
/// are the limiter's ceiling, the quiet one's (`threshold_48k`, under the
/// loudness floor) the codec's.
#[cfg(feature = "ffmpeg")]
const OPUS_PEAK: f64 = 0.25;

/// The fixture: its bytes and `__metadata__`.
struct MasterFixture {
    bytes: Vec<u8>,
    metadata: BTreeMap<String, String>,
}

impl MasterFixture {
    /// The fixture without the Opus round trip.
    fn load() -> Self {
        Self::load_path(testdata!("mastering/caramel.safetensors"))
    }

    /// The fixture with the Opus round trip.
    fn load_opus() -> Self {
        Self::load_path(testdata!("mastering/caramel_opus.safetensors"))
    }

    fn load_path(path: PathBuf) -> Self {
        let bytes = fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let (_, header) = SafeTensors::read_metadata(&bytes).unwrap();
        let metadata = header
            .metadata()
            .clone()
            .unwrap_or_default()
            .into_iter()
            .collect();
        Self { bytes, metadata }
    }

    /// The cases, by name: the metadata's JSON map.
    fn cases(&self) -> BTreeMap<String, serde_json::Value> {
        serde_json::from_str(&self.metadata["cases"]).unwrap()
    }

    /// An `F32` tensor's values.
    fn f32s(
        &self,
        name: &str,
    ) -> Vec<f32> {
        self.try_f32s(name)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    /// An `F32` tensor's values, or the file's error (a tensor it lacks).
    fn try_f32s(
        &self,
        name: &str,
    ) -> Result<Vec<f32>, SafeTensorError> {
        let file = SafeTensors::deserialize(&self.bytes).unwrap();
        let view = file.tensor(name)?;
        assert_eq!(view.dtype(), Dtype::F32, "{name}");
        Ok(view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect())
    }
}

/// The fixture is `_master_audio`'s with `ffmpeg` hidden, from the pinned
/// caramel.py, at the release's 0.001 peak.
#[test]
fn test_fixture_pins() {
    let fixture = MasterFixture::load();
    let meta = &fixture.metadata;
    assert_eq!(
        meta["caramel_py_sha256"],
        "d9950fcaf615df64dcf381fb87fc3a3ec9d662c6e0141121a87ee43009bae47b"
    );
    assert_eq!(meta["scipy"], "1.15.3");
    assert_eq!(meta["pyloudnorm"], "0.2.0");
    assert_eq!(meta["ffmpeg"], "hidden");
    assert_eq!(
        meta["min_peak"].parse::<f64>().unwrap(),
        CARAMEL_MASTER_MIN_PEAK
    );
}

/// The release master less its Opus round trip: the chain `_master_audio`
/// runs with no `ffmpeg`.
fn release_master_less_opus() -> TtsAudioStage {
    let mut master = caramel_release_master();
    master
        .steps
        .retain(|step| !matches!(step, TtsAudioStep::OpusRoundTrip(_)));
    assert_eq!(master.steps.len(), 3);
    master
}

/// Every case through the release master less its Opus step is
/// `_master_audio`'s output with no `ffmpeg`: the mastered ones within
/// [`OUTPUT_REL`], the ones under the release's peak returned as they are,
/// to the bit. The cases reach one, two and three passes, the limiter, the
/// ceiling scale, and both sides of the peak.
#[test]
fn test_release_master_less_opus_matches_master_audio() {
    let fixture = MasterFixture::load();
    let master = release_master_less_opus();
    let cases = fixture.cases();
    assert_eq!(cases.len(), 7);
    let (mut worst, mut passes, mut kept) = ((0.0f64, String::new()), Vec::new(), 0);
    for (name, case) in &cases {
        let rate = case["sample_rate"].as_u64().unwrap() as u32;
        let x = fixture.f32s(&format!("master.{name}.samples"));
        let want = fixture.f32s(&format!("master.{name}.output"));
        assert_eq!(
            x.len(),
            case["samples"].as_u64().unwrap() as usize,
            "{name}"
        );
        let out = master.apply(&x, rate);
        assert!(out.notes.is_empty(), "{name}: {:?}", out.notes);
        let got = out.samples;
        assert_eq!(got.len(), want.len(), "{name}");
        if !case["mastered"].as_bool().unwrap() {
            assert_eq!(got, x, "{name}: left as it is");
            assert_eq!(want, x, "{name}: the release left it");
            kept += 1;
            continue;
        }
        passes.push(case["passes"].as_u64().unwrap());
        let scale = want.iter().fold(0.0f64, |m, &v| m.max(f64::from(v).abs()));
        let gap = got.iter().zip(&want).fold(0.0f64, |m, (&a, &e)| {
            m.max((f64::from(a) - f64::from(e)).abs())
        }) / scale;
        assert!(gap <= OUTPUT_REL, "{name}: {gap:.2e}");
        if gap >= worst.0 {
            worst = (gap, name.clone());
        }
    }
    assert_eq!(kept, 2, "near silence and silence");
    for want in 1..=3 {
        assert!(passes.contains(&want), "{want} passes");
    }
    assert!(
        cases.values().any(|c| c["ceiling_scaled"] == true),
        "a ceiling scale"
    );
    eprintln!(
        "release master: samples within {:.2e} at {}",
        worst.0, worst.1
    );
}

/// The release master's name and steps: the Opus round trip, the
/// release's, third, between the presence EQ and the loudness step.
#[test]
fn test_release_master() {
    let master = caramel_release_master();
    assert_eq!(master.name, CARAMEL_RELEASE_MASTER);
    assert_eq!(master.min_peak, 0.001);
    assert_eq!(master.steps.len(), 4);
    assert!(matches!(master.steps[1], TtsAudioStep::PeakingEq(_)));
    assert_eq!(
        master.steps[2],
        TtsAudioStep::OpusRoundTrip(OpusRoundTrip::new())
    );
    assert!(matches!(master.steps[3], TtsAudioStep::Loudness(_)));
    master.try_check(48_000).unwrap();
    master.try_check(24_000).unwrap();
}

/// `ffmpeg -version`'s first line when the Opus round trip can run here
/// (the `ffmpeg` feature, and an `ffmpeg` on the `PATH`), else `None`.
fn opus_runs_here() -> Option<String> {
    cfg_select! {
        feature = "ffmpeg" => FfmpegFrames::try_ffmpeg_version().ok(),
        _ => None,
    }
}

/// Where the Opus round trip cannot run, the whole release master skips it
/// with a note, once for each mastered take, and is `_master_audio`'s output
/// with no `ffmpeg`, to the bit: the master less its Opus step.
#[test]
fn test_release_master_without_ffmpeg() {
    if let Some(version) = opus_runs_here() {
        eprintln!(
            "test_release_master_without_ffmpeg: skipped: the Opus round trip runs ({version})"
        );
        return;
    }
    let fixture = MasterFixture::load();
    let (master, less) = (caramel_release_master(), release_master_less_opus());
    for (name, case) in &fixture.cases() {
        let rate = case["sample_rate"].as_u64().unwrap() as u32;
        let x = fixture.f32s(&format!("master.{name}.samples"));
        let out = master.apply(&x, rate);
        assert_eq!(out.samples, less.apply(&x, rate).samples, "{name}");
        if case["mastered"].as_bool().unwrap() {
            assert_eq!(out.notes.len(), 1, "{name}: {:?}", out.notes);
            assert_eq!(out.notes[0].stage, CARAMEL_RELEASE_MASTER);
            assert!(
                out.notes[0].note.contains("Opus round trip is skipped"),
                "{name}: {:?}",
                out.notes
            );
        } else {
            assert!(out.notes.is_empty(), "{name}: {:?}", out.notes);
        }
    }
}

/// The Opus fixture is `_master_audio`'s with an `ffmpeg` with libopus,
/// from the pinned caramel.py, over five of the cases, the first fixture's
/// inputs.
#[test]
fn test_opus_fixture_pins() {
    let fixture = MasterFixture::load_opus();
    let meta = &fixture.metadata;
    assert_eq!(
        meta["caramel_py_sha256"],
        "d9950fcaf615df64dcf381fb87fc3a3ec9d662c6e0141121a87ee43009bae47b"
    );
    assert!(
        meta["ffmpeg_version"].starts_with("ffmpeg version "),
        "{}",
        meta["ffmpeg_version"]
    );
    assert_eq!(meta["libopus"], "yes");
    assert_eq!(
        meta["inputs"],
        "mastering/caramel.safetensors master.{case}.samples"
    );
    assert_eq!(
        meta["min_peak"].parse::<f64>().unwrap(),
        CARAMEL_MASTER_MIN_PEAK
    );
    let (cases, plain) = (fixture.cases(), MasterFixture::load().cases());
    assert_eq!(cases.len(), 5);
    for (name, case) in &cases {
        assert_eq!(case["samples"], plain[name]["samples"], "{name}");
        assert_eq!(case["sample_rate"], plain[name]["sample_rate"], "{name}");
    }
}

/// The integrated loudness of `x` at `rate`, measured as the release
/// measures it: padded with zeros to 0.4 s.
#[cfg(feature = "ffmpeg")]
fn padded_loudness(
    x: &[f32],
    rate: u32,
) -> f64 {
    let mut padded: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    let measured = (f64::from(rate) * 0.4).round() as usize;
    if padded.len() < measured {
        padded.resize(measured, 0.0);
    }
    Bs1770LoudnessMeter::BS1770.integrated_loudness(f64::from(rate), &[&padded])
}

/// The RMS of `got - want` over the RMS of `want`.
#[cfg(feature = "ffmpeg")]
fn rms_gap(
    got: &[f64],
    want: &[f64],
) -> f64 {
    let error: f64 = got.iter().zip(want).map(|(a, e)| (a - e) * (a - e)).sum();
    let energy: f64 = want.iter().map(|e| e * e).sum();
    (error / energy).sqrt()
}

/// With the `ffmpeg` feature and an `ffmpeg` here, the whole release master
/// against `_master_audio` with one: each take exactly as long as its input,
/// no note, its loudness within [`OPUS_LUFS`] and its peak within
/// [`OPUS_PEAK`] of the release's (and under the limiter's ceiling), its
/// samples within [`OPUS_OUTPUT_RMS`]; and the Opus round trip alone, after
/// the release's filters, within [`OPUS_ROUND_TRIP_RMS`] of the release's.
#[cfg(feature = "ffmpeg")]
#[test]
fn test_release_master_with_opus() {
    let Some(version) = opus_runs_here() else {
        eprintln!("test_release_master_with_opus: skipped: no `ffmpeg` on the PATH");
        return;
    };
    let (fixture, inputs) = (MasterFixture::load_opus(), MasterFixture::load());
    let master = caramel_release_master();
    let ceiling = 10.0f64.powf(-1.35 / 20.0);
    let wide = |v: &[f32]| v.iter().map(|&s| f64::from(s)).collect::<Vec<f64>>();
    let peak = |v: &[f32]| v.iter().fold(0.0f64, |m, &s| m.max(f64::from(s).abs()));
    // The worst gap of the samples, the loudness, the peak and the round trip.
    let mut worst = [0.0f64; 4];
    let cases = fixture.cases();
    for (name, case) in &cases {
        let rate = case["sample_rate"].as_u64().unwrap() as u32;
        let x = inputs.f32s(&format!("master.{name}.samples"));
        let want = fixture.f32s(&format!("opus.{name}.output"));
        let out = master.apply(&x, rate);
        assert!(out.notes.is_empty(), "{name}: {:?}", out.notes);
        let got = out.samples;
        assert_eq!(got.len(), x.len(), "{name}: exact length");
        assert_eq!(want.len(), x.len(), "{name}");

        let gap = rms_gap(&wide(&got), &wide(&want));
        assert!(gap <= OPUS_OUTPUT_RMS, "{name}: samples within {gap:.2e}");
        worst[0] = worst[0].max(gap);

        let (got_lufs, want_lufs) = (padded_loudness(&got, rate), padded_loudness(&want, rate));
        match case["lufs"].as_f64() {
            Some(lufs) => {
                assert!(
                    (want_lufs - lufs).abs() < 1e-9,
                    "{name}: {want_lufs} vs {lufs}"
                );
                let gap = (got_lufs - want_lufs).abs();
                assert!(gap <= OPUS_LUFS, "{name}: {got_lufs} vs {want_lufs} LUFS");
                worst[1] = worst[1].max(gap);
            }
            None => assert!(
                got_lufs < Bs1770LoudnessMeter::ABSOLUTE_GATE_LUFS,
                "{name}: {got_lufs} LUFS"
            ),
        }

        let (got_peak, want_peak) = (peak(&got), peak(&want));
        assert!(got_peak <= ceiling + 1e-6, "{name}: peak {got_peak}");
        let gap = (got_peak - want_peak).abs() / want_peak;
        assert!(gap <= OPUS_PEAK, "{name}: peak {got_peak} vs {want_peak}");
        worst[2] = worst[2].max(gap);

        if let Ok(release) = fixture.try_f32s(&format!("opus.{name}.round_trip")) {
            let mut filtered = wide(&x);
            for step in &master.steps[..2] {
                let TtsAudioStepOutput::Applied(y) = step.apply(&filtered, rate) else {
                    panic!("{name}: a filter runs");
                };
                filtered = y;
            }
            let round_trip = OpusRoundTrip::new().round_trip(&filtered, rate);
            assert_eq!(round_trip.len(), x.len(), "{name}");
            let gap = rms_gap(&round_trip, &wide(&release));
            assert!(
                gap <= OPUS_ROUND_TRIP_RMS,
                "{name}: round trip within {gap:.2e}"
            );
            worst[3] = worst[3].max(gap);
        }
    }
    assert_eq!(
        cases
            .keys()
            .filter(|name| fixture.try_f32s(&format!("opus.{name}.round_trip")).is_ok())
            .count(),
        2
    );
    eprintln!(
        "release master with Opus ({version}): samples within {:.2e} (RMS), loudness within \
         {:.2e} LU, peak within {:.2e}, round trip within {:.2e} (RMS)",
        worst[0], worst[1], worst[2], worst[3]
    );
}
