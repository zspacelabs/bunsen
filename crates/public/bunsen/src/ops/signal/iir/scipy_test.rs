//! # Parity against scipy
//!
//! The designs and filters against `testdata/iir/filters.safetensors`,
//! written once by `validation/tools/gen_caramel2_post_fixtures.py` from
//! scipy 1.15.3 (`butter(..., output="sos")`, `sosfilt`, `lfilter`), all in
//! `f64`. Nothing here runs Python.

use alloc::collections::BTreeMap;
use std::fs;

use safetensors::{
    Dtype,
    SafeTensors,
};

use crate::{
    ops::signal::iir::{
        BiquadCoefficients,
        ButterworthDesign,
        IirBand,
        RbjPeakingEq,
        SecondOrderSections,
    },
    support::testing::testdata,
};

/// The most a designed section's coefficient may stray from scipy's,
/// relative to the largest coefficient of its row: room for another
/// platform's `sin`, `cos` and `tan`. Measured (2026-12-23, `x86_64` Linux): 0
/// (bit-equal) for every design.
const SOS_REL: f64 = 1e-12;

/// The most a filtered sample may stray from scipy's, relative to the
/// largest sample of scipy's output, when both apply the same coefficients.
/// Measured (2026-12-23, `x86_64` Linux): 0 (bit-equal) for `sosfilt` and
/// `lfilter`, `f64` and `f32` samples.
const FILTER_REL: f64 = 1e-13;

/// The most a filtered sample may stray from scipy's, relative to the
/// largest sample of scipy's output, through bunsen's own design: room for
/// a coefficient's last bits, amplified by poles near `z = 1` (the 8th-order
/// 50 Hz high-pass). Measured (2026-12-23, `x86_64` Linux): 0 (bit-equal) for
/// every design and both peaking biquads.
const DESIGN_FILTER_REL: f64 = 1e-11;

/// The fixture: its bytes and `__metadata__`.
struct ScipyFixture {
    bytes: Vec<u8>,
    metadata: BTreeMap<String, String>,
}

impl ScipyFixture {
    fn load() -> Self {
        let path = testdata!("iir/filters.safetensors");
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

    fn has(
        &self,
        name: &str,
    ) -> bool {
        SafeTensors::deserialize(&self.bytes)
            .unwrap()
            .names()
            .contains(&name)
    }

    fn f64s(
        &self,
        name: &str,
    ) -> Vec<f64> {
        self.values(name).1
    }

    fn f32s(
        &self,
        name: &str,
    ) -> Vec<f32> {
        self.values(name).1.into_iter().map(|v| v as f32).collect()
    }

    /// The sections stored under `{name}.sos`.
    fn sos(
        &self,
        name: &str,
    ) -> SecondOrderSections {
        let (shape, values) = self.values(&format!("{name}.sos"));
        assert_eq!(shape[1], 6, "{name}.sos");
        SecondOrderSections::new(values.as_chunks::<6>().0.to_vec())
    }

    /// A JSON map from the metadata.
    fn cases(
        &self,
        key: &str,
    ) -> BTreeMap<String, serde_json::Value> {
        serde_json::from_str(&self.metadata[key]).unwrap()
    }
}

/// The largest `|actual - expected|`, over the largest `|expected|`.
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
    gap / scale
}

/// The design a case's metadata names.
fn design(case: &serde_json::Value) -> (ButterworthDesign, f64) {
    let order = case["order"].as_u64().unwrap() as usize;
    let cutoffs: Vec<f64> = case["cutoff_hz"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let band = match case["btype"].as_str().unwrap() {
        "lowpass" => IirBand::LowPass {
            cutoff_hz: cutoffs[0],
        },
        "highpass" => IirBand::HighPass {
            cutoff_hz: cutoffs[0],
        },
        "bandpass" => IirBand::BandPass {
            low_hz: cutoffs[0],
            high_hz: cutoffs[1],
        },
        other => panic!("btype {other}"),
    };
    (
        ButterworthDesign { order, band },
        case["sample_rate"].as_f64().unwrap(),
    )
}

/// The fixture is scipy 1.15.3's, generated against the pinned `caramel.py`,
/// and carries the release's three designs and its peaking biquad.
#[test]
fn test_fixture_pins() {
    let fixture = ScipyFixture::load();
    assert_eq!(fixture.metadata["scipy"], "1.15.3");
    assert_eq!(fixture.metadata["numpy"], "2.2.6");
    assert_eq!(
        fixture.metadata["caramel_py_sha256"],
        "d9950fcaf615df64dcf381fb87fc3a3ec9d662c6e0141121a87ee43009bae47b"
    );
    let designs = fixture.cases("designs");
    for name in ["hp2_72hz_48k", "bp3_80_3400hz_48k", "bp3_150_3400hz_48k"] {
        assert!(designs.contains_key(name), "{name}");
    }
    assert!(
        fixture
            .cases("peaking")
            .contains_key("peak_2700hz_p1db_q0p8_48k")
    );
}

/// Every design's sections are scipy's `butter(..., output="sos")`: the same
/// number, in the same order, each coefficient within [`SOS_REL`] of its
/// row's scale.
#[test]
fn test_butterworth_sections_match_scipy() {
    let fixture = ScipyFixture::load();
    let mut worst = (0.0f64, String::from("none"));
    for (name, case) in fixture.cases("designs") {
        let (design, rate) = design(&case);
        let actual = design.sos(rate);
        let expected = fixture.sos(&name);
        assert_eq!(actual.len(), expected.len(), "{name}: sections");
        for (s, (a, e)) in actual
            .sections()
            .iter()
            .zip(expected.sections())
            .enumerate()
        {
            let gap = relative_gap(a, e);
            assert!(
                gap <= SOS_REL,
                "{name} section {s}: {a:?} vs scipy {e:?} ({gap:.2e})"
            );
            if gap > worst.0 {
                worst = (gap, name.clone());
            }
        }
    }
    eprintln!(
        "sections: worst relative gap {:.2e} at {}",
        worst.0, worst.1
    );
}

/// `sosfilt` over scipy's own sections is scipy's `sosfilt`, `f64` and `f32`
/// samples; through bunsen's designs, within [`DESIGN_FILTER_REL`].
#[test]
fn test_sosfilt_matches_scipy() {
    let fixture = ScipyFixture::load();
    let noise = fixture.f64s("noise");
    let noise_f32 = fixture.f32s("noise_f32");
    let (mut same, mut designed) = (0.0f64, (0.0f64, String::from("none")));
    for (name, case) in fixture.cases("designs") {
        let expected = fixture.f64s(&format!("{name}.noise_out"));
        let gap = relative_gap(&fixture.sos(&name).sosfilt(&noise), &expected);
        assert!(gap <= FILTER_REL, "{name}: sosfilt {gap:.2e}");
        same = same.max(gap);

        let (design, rate) = design(&case);
        let gap = relative_gap(&design.sos(rate).sosfilt(&noise), &expected);
        assert!(gap <= DESIGN_FILTER_REL, "{name}: designed {gap:.2e}");
        if gap > designed.0 {
            designed = (gap, name.clone());
        }

        let key = format!("{name}.noise_f32_out");
        if fixture.has(&key) {
            let gap = relative_gap(&fixture.sos(&name).sosfilt(&noise_f32), &fixture.f64s(&key));
            assert!(gap <= FILTER_REL, "{name}: sosfilt of f32 {gap:.2e}");
        }
    }
    eprintln!(
        "sosfilt: scipy's sections within {same:.2e}; designed within {:.2e} at {}",
        designed.0, designed.1
    );
}

/// The peaking biquads are the cookbook's as `_master_audio` writes them, and
/// `lfilter` is scipy's; the release's first two mastering steps (the
/// high-pass, then the peaking biquad) are scipy's.
#[test]
fn test_peaking_lfilter_matches_scipy() {
    let fixture = ScipyFixture::load();
    let noise = fixture.f64s("noise");
    for (name, case) in fixture.cases("peaking") {
        let peak = RbjPeakingEq {
            center_hz: case["center_hz"].as_f64().unwrap(),
            gain_db: case["gain_db"].as_f64().unwrap(),
            q: case["q"].as_f64().unwrap(),
        };
        let coefficients = peak.coefficients(case["sample_rate"].as_f64().unwrap());
        let ba = fixture.f64s(&format!("{name}.ba"));
        let gap = relative_gap(&coefficients.b(), &ba[..3])
            .max(relative_gap(&coefficients.a(), &ba[3..]));
        assert!(gap <= SOS_REL, "{name}: coefficients {gap:.2e}");

        let scipy =
            BiquadCoefficients::new(ba[..3].try_into().unwrap(), ba[3..].try_into().unwrap());
        let expected = fixture.f64s(&format!("{name}.noise_out"));
        let gap = relative_gap(&scipy.lfilter(&noise), &expected);
        assert!(gap <= FILTER_REL, "{name}: lfilter {gap:.2e}");
        let gap = relative_gap(&coefficients.lfilter(&noise), &expected);
        assert!(gap <= DESIGN_FILTER_REL, "{name}: designed {gap:.2e}");
    }

    let high_pass = ButterworthDesign::high_pass(2, 72.0).sos(48000.0);
    let presence = RbjPeakingEq {
        center_hz: 2700.0,
        gain_db: 1.0,
        q: 0.8,
    }
    .coefficients(48000.0);
    let chain = presence.lfilter(&high_pass.sosfilt(&noise));
    let gap = relative_gap(&chain, &fixture.f64s("master.hpf_peaking_out"));
    eprintln!("mastering high-pass + presence: within {gap:.2e}");
    assert!(gap <= DESIGN_FILTER_REL, "mastering chain {gap:.2e}");
}
