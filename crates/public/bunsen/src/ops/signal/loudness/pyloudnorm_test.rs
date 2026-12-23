//! # Parity against pyloudnorm, scipy and the release
//!
//! The meter and the normalizer against
//! `testdata/loudness/loudness.safetensors`, written once by
//! `validation/tools/gen_caramel2_post_fixtures.py`: pyloudnorm 0.2.0's
//! integrated and per-block loudness over short, long, clipped, sub-gate,
//! silent and multichannel inputs, and the release's loudness normalization
//! (`_master_audio`'s gain passes and limiter, through scipy 1.15.3's `ndimage`
//! and numpy 2.2.6) over inputs that are and are not limited, all in `f64`.
//! Nothing here runs Python.

use alloc::collections::BTreeMap;
use std::fs;

use safetensors::{
    Dtype,
    SafeTensors,
};

use crate::{
    ops::signal::{
        iir::{
            ButterworthDesign,
            RbjPeakingEq,
        },
        loudness::{
            Bs1770LoudnessMeter,
            LimitedLoudnessNormalizer,
        },
    },
    support::testing::testdata,
};

/// The most a loudness (integrated or per block, in LU) may stray from
/// pyloudnorm's: room for another platform's `sin`, `cos`, `pow` and
/// `log10`. Measured (2026-12-23, `x86_64` Linux): 0 (bit-equal) for every
/// meter case and every pass of every normalizer case.
const LOUDNESS_LU: f64 = 1e-9;

/// The most a normalized sample may stray from the release's, relative to
/// the largest sample of its output: room for the platform's `pow`, `log10`
/// and `exp`, and for the filters before the limiter. Measured (2026-12-23,
/// `x86_64` Linux): 0 (bit-equal) for every case.
const OUTPUT_REL: f64 = 1e-12;

/// The fixture: its bytes and `__metadata__`.
struct LoudnessFixture {
    bytes: Vec<u8>,
    metadata: BTreeMap<String, String>,
}

impl LoudnessFixture {
    fn load() -> Self {
        let path = testdata!("loudness/loudness.safetensors");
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

    /// A tensor's shape and values, as `f64` (`F64` as stored, `F32`
    /// widened).
    fn values(
        &self,
        name: &str,
    ) -> (Vec<usize>, Vec<f64>) {
        let file = SafeTensors::deserialize(&self.bytes).unwrap();
        let view = file.tensor(name).unwrap_or_else(|e| panic!("{name}: {e}"));
        let values = match view.dtype() {
            Dtype::F64 => view
                .data()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| f64::from_le_bytes(c))
                .collect(),
            Dtype::F32 => view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f64::from(f32::from_le_bytes(c)))
                .collect(),
            other => panic!("{name}: {other:?}"),
        };
        (view.shape().to_vec(), values)
    }

    fn f64s(
        &self,
        name: &str,
    ) -> Vec<f64> {
        self.values(name).1
    }

    /// A JSON map from the metadata.
    fn cases(
        &self,
        key: &str,
    ) -> BTreeMap<String, serde_json::Value> {
        serde_json::from_str(&self.metadata[key]).unwrap()
    }

    /// A meter case's channels: `[n]` mono or `[n, channels]` interleaved;
    /// the long case rebuilt from its pattern and segment gains.
    fn meter_channels(
        &self,
        name: &str,
    ) -> Vec<Vec<f64>> {
        if name == "long_16k" {
            let pattern = self.f64s("meter.long_16k.pattern");
            let gains = self.f64s("meter.long_16k.gains");
            return vec![
                gains
                    .iter()
                    .flat_map(|&g| pattern.iter().map(move |&p| g * p))
                    .collect(),
            ];
        }
        let (shape, values) = self.values(&format!("meter.{name}.samples"));
        let channels = if shape.len() == 1 { 1 } else { shape[1] };
        (0..channels)
            .map(|c| values.iter().skip(c).step_by(channels).copied().collect())
            .collect()
    }
}

/// The gap between two loudness values; 0 when both are the same infinity.
fn loudness_gap(
    actual: f64,
    expected: f64,
) -> f64 {
    if actual == expected {
        0.0
    } else {
        (actual - expected).abs()
    }
}

/// The largest `|actual - expected|`, over the largest `|expected|` (the gap
/// itself when `expected` is all zeros).
fn relative_gap(
    actual: &[f64],
    expected: &[f64],
) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let scale = expected.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let gap = actual
        .iter()
        .zip(expected)
        .fold(0.0f64, |m, (a, e)| m.max((a - e).abs()));
    if scale == 0.0 { gap } else { gap / scale }
}

/// The fixture is pyloudnorm 0.2.0's and scipy 1.15.3's, generated against
/// the pinned `caramel.py`, with its limiter cases checked against the
/// release's `_master_audio`; its settings are the speech preset's.
#[test]
fn test_fixture_pins() {
    let fixture = LoudnessFixture::load();
    assert_eq!(fixture.metadata["pyloudnorm"], "0.2.0");
    assert_eq!(fixture.metadata["scipy"], "1.15.3");
    assert_eq!(fixture.metadata["numpy"], "2.2.6");
    assert_eq!(
        fixture.metadata["caramel_py_sha256"],
        "d9950fcaf615df64dcf381fb87fc3a3ec9d662c6e0141121a87ee43009bae47b"
    );
    assert_eq!(fixture.metadata["release_checked_cases"], "8");
    let settings: serde_json::Value = serde_json::from_str(&fixture.metadata["limiter"]).unwrap();
    let preset = LimitedLoudnessNormalizer::SPEECH_MINUS_16_LUFS;
    let limiter = preset.limiter;
    for (key, value) in [
        ("target_lufs", preset.target_lufs),
        ("max_gain_db", preset.max_gain_db),
        ("quiet_floor_lufs", preset.quiet_floor_lufs),
        ("max_passes", preset.max_passes as f64),
        ("settle_lu", preset.settle_lu),
        ("measure_seconds", preset.measure_seconds),
        ("peak_window_seconds", limiter.peak_window_seconds),
        ("ceiling_db", limiter.ceiling_db),
        ("hold_width", limiter.hold_width as f64),
        ("hold_origin", limiter.hold_origin as f64),
        ("smoothing_sigma", limiter.smoothing_sigma),
        ("smoothing_truncate", limiter.smoothing_truncate),
    ] {
        assert_eq!(settings[key].as_f64(), Some(value), "{key}");
    }
}

/// Integrated and per-block loudness are pyloudnorm's, within
/// [`LOUDNESS_LU`]; silence and sub-gate inputs are `-inf`, as pyloudnorm's.
#[test]
fn test_meter_matches_pyloudnorm() {
    let fixture = LoudnessFixture::load();
    let meter = Bs1770LoudnessMeter::BS1770;
    let mut worst = (0.0f64, String::from("none"));
    let cases = fixture.cases("meters");
    assert_eq!(cases.len(), 9);
    for (name, case) in cases {
        let rate = case["sample_rate"].as_f64().unwrap();
        let channels = fixture.meter_channels(&name);
        assert_eq!(channels.len() as u64, case["channels"].as_u64().unwrap());
        assert_eq!(channels[0].len() as u64, case["samples"].as_u64().unwrap());
        let slices: Vec<&[f64]> = channels.iter().map(Vec::as_slice).collect();

        let expected = fixture.f64s(&format!("meter.{name}.integrated"))[0];
        let actual = meter.integrated_loudness(rate, &slices);
        let gap = loudness_gap(actual, expected);
        assert!(gap <= LOUDNESS_LU, "{name}: {actual} vs {expected}");
        if name.starts_with("silent") || name.starts_with("below_gate") {
            assert_eq!(actual, f64::NEG_INFINITY, "{name}");
        }

        let expected = fixture.f64s(&format!("meter.{name}.blocks"));
        let actual = meter.try_block_loudness(rate, &slices).unwrap();
        assert_eq!(actual.len(), expected.len(), "{name}: blocks");
        for (j, (a, e)) in actual.iter().zip(&expected).enumerate() {
            let block = loudness_gap(*a, *e);
            assert!(block <= LOUDNESS_LU, "{name} block {j}: {a} vs {e}");
            if block > worst.0 {
                worst = (block, format!("{name} block {j}"));
            }
        }
        if gap > worst.0 {
            worst = (gap, name.clone());
        }
    }
    eprintln!("meter: worst gap {:.2e} LU at {}", worst.0, worst.1);
}

/// The normalizer's preset is the release's loudness normalization: after
/// the release's high-pass and presence EQ (the iir tests hold those to
/// scipy), each case's passes (gain, limited or not, loudness after), its
/// ceiling scale and its samples, within [`LOUDNESS_LU`] and [`OUTPUT_REL`].
#[test]
fn test_normalizer_matches_release() {
    let fixture = LoudnessFixture::load();
    let normalizer = LimitedLoudnessNormalizer::SPEECH_MINUS_16_LUFS;
    let presence = RbjPeakingEq {
        center_hz: 2700.0,
        gain_db: 1.0,
        q: 0.8,
    };
    let (mut worst_lu, mut worst_rel) = (0.0f64, (0.0f64, String::from("none")));
    let cases = fixture.cases("limiters");
    assert_eq!(cases.len(), 9);
    let mut pass_counts = Vec::new();
    for (name, case) in cases {
        let rate = case["sample_rate"].as_f64().unwrap();
        let x = fixture.f64s(&format!("limiter.{name}.samples"));
        let high_pass = ButterworthDesign::high_pass(2, 72.0).sos(rate);
        let y = presence.coefficients(rate).lfilter(&high_pass.sosfilt(&x));
        let out = normalizer.normalize(&y, rate);

        let before = fixture.f64s(&format!("limiter.{name}.before"))[0];
        worst_lu = worst_lu.max(loudness_gap(out.before_lufs, before));
        assert!(
            loudness_gap(out.before_lufs, before) <= LOUDNESS_LU,
            "{name}: before {} vs {before}",
            out.before_lufs
        );
        let gains = fixture.f64s(&format!("limiter.{name}.gains"));
        let afters = fixture.f64s(&format!("limiter.{name}.afters"));
        let limited: Vec<bool> = case["limited"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();
        assert_eq!(out.passes.len(), gains.len(), "{name}: passes");
        for (p, pass) in out.passes.iter().enumerate() {
            let gap =
                loudness_gap(pass.gain_db, gains[p]).max(loudness_gap(pass.after_lufs, afters[p]));
            assert!(gap <= LOUDNESS_LU, "{name} pass {p}: {pass:?}");
            assert_eq!(pass.limited, limited[p], "{name} pass {p}");
            worst_lu = worst_lu.max(gap);
        }
        assert_eq!(
            out.ceiling_scaled,
            case["ceiling_scaled"].as_bool().unwrap(),
            "{name}"
        );
        let gap = relative_gap(
            &out.samples,
            &fixture.f64s(&format!("limiter.{name}.output")),
        );
        assert!(gap <= OUTPUT_REL, "{name}: output {gap:.2e}");
        if gap > worst_rel.0 {
            worst_rel = (gap, name.clone());
        }
        pass_counts.push(out.passes.len());
    }
    // The cases reach one, two and three passes.
    for passes in 1..=3 {
        assert!(pass_counts.contains(&passes), "{passes} passes");
    }
    eprintln!(
        "normalizer: loudness within {worst_lu:.2e} LU; samples within {:.2e} at {}",
        worst_rel.0, worst_rel.1
    );
}
