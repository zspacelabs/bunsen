//! # The scorer against `_score_candidates`
//!
//! [`CaramelBestOfScorer`] against `testdata/best_of/caramel.safetensors`,
//! written once by `validation/tools/gen_caramel2_post_fixtures.py`; nothing
//! here runs Python. The fixture is caramel.py's own `_score_candidates` over
//! fixed candidates at 48 kHz (speech-like takes as 16-bit PCM: clean, with
//! murmur in the pauses, creaky, breathy, long, brief, too quiet to voice, too
//! short to score; latents along the voice's reference latent or astray), in
//! eight cases: the four flaws against a clean take, duration consensus, the
//! stop penalty, no take stopped, speaker match alone, the skipped takes,
//! nothing scored, and a single candidate. Each case records the index the
//! release chose and every candidate's features, read from the release's own
//! frame.

use alloc::collections::BTreeMap;
use std::fs;

use safetensors::{
    Dtype,
    SafeTensors,
};
use serial_test::serial;

use super::*;
use crate::support::testing::{
    guarded_performance_device,
    testdata,
};

/// The most a feature may stray from the release's, absolute: room for the
/// frames' `f32` sums in another order than numpy's, and the transforms'
/// `f32` rounding against numpy's `pocketfft`. Measured (2026-12-23): on wgpu
/// f32 (card 1, the FFT kernels), `6.1e-6` (`hnr`), `2.8e-8` (`bleed`),
/// `1.3e-7` (`sim`), `1.6e-5` (`score`); on the CPU (the DFT by matmul),
/// `8.9e-7` (`hnr`) and `2.5e-6` (`score`), the rest the same; the lengths,
/// the fry fractions and the stop penalties exact. The closest choice the
/// cases make is by 0.073 (`consensus`).
const FEATURE_ABS: f64 = 1e-4;

/// The fixture: its bytes and `__metadata__`.
struct BestOfFixture {
    bytes: Vec<u8>,
    metadata: BTreeMap<String, String>,
}

impl BestOfFixture {
    fn load() -> Self {
        let path = testdata!("best_of/caramel.safetensors");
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
        let file = SafeTensors::deserialize(&self.bytes).unwrap();
        let view = file.tensor(name).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(view.dtype(), Dtype::F32, "{name}");
        view.data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    /// A candidate's waveform: its 16-bit PCM over 32768, as the generator
    /// handed it to the release.
    fn audio(
        &self,
        name: &str,
    ) -> Vec<f32> {
        let file = SafeTensors::deserialize(&self.bytes).unwrap();
        let name = format!("audio.{name}");
        let view = file.tensor(&name).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(view.dtype(), Dtype::I16, "{name}");
        view.data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f32::from(i16::from_le_bytes(c)) / 32768.0)
            .collect()
    }
}

/// The features by the fixture's (caramel.py's) names.
fn named(f: &CaramelBestOfFeatures) -> [(&'static str, f64); 9] {
    [
        ("dur", f.duration),
        ("hnr", f.hnr),
        ("fry_frac", f.fry_fraction),
        ("bleed", f.bleed),
        ("bleed_pen", f.bleed_penalty),
        ("sim", f.similarity),
        ("dur_dev", f.duration_deviation),
        ("stop_pen", f.stop_penalty),
        ("score", f.score),
    ]
}

/// The fixture is `_score_candidates`' at the release's rate, from the
/// pinned caramel.py.
#[test]
fn test_fixture_pins() {
    let fixture = BestOfFixture::load();
    let meta = &fixture.metadata;
    assert_eq!(
        meta["caramel_py_sha256"],
        "d9950fcaf615df64dcf381fb87fc3a3ec9d662c6e0141121a87ee43009bae47b"
    );
    assert_eq!(meta["scipy"], "1.15.3");
    assert_eq!(meta["numpy"], "2.2.6");
    assert_eq!(meta["sample_rate"], "48000");
    assert_eq!(fixture.cases().len(), 8);
}

/// Every case: the release's choice, its median length, and each
/// candidate's features within [`FEATURE_ABS`] (scored or not, as the
/// release scored it).
#[test]
#[serial]
fn test_scorer_matches_score_candidates() {
    let (device, _memory) = guarded_performance_device();
    let fixture = BestOfFixture::load();
    let scorer = CaramelBestOfScorer::try_new(48000).unwrap();
    let reference = fixture.f32s("reference");
    let mut worst: BTreeMap<&str, f64> = BTreeMap::new();
    let mut chosen = Vec::new();
    for (name, case) in fixture.cases() {
        let candidates: Vec<CaramelBestOfCandidate> = case["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| CaramelBestOfCandidate {
                latents: fixture.f32s(&format!("latents.{}", c["latents"].as_str().unwrap())),
                samples: fixture.audio(c["audio"].as_str().unwrap()),
                stopped: c["stopped"].as_bool().unwrap(),
            })
            .collect();
        let pick = scorer.pick(&candidates, &reference, &device);
        let want = case["chosen"].as_u64().unwrap() as usize;
        assert_eq!(pick.chosen, want, "{name}: the chosen candidate");
        chosen.push((name.clone(), want));
        if let Some(median) = case["median_duration"].as_f64() {
            assert_eq!(pick.median_duration, Some(median), "{name}: the median");
        }
        let theirs = case["features"].as_array().unwrap();
        assert_eq!(pick.features.len(), theirs.len(), "{name}");
        for (i, (ours, theirs)) in pick.features.iter().zip(theirs).enumerate() {
            match (ours, theirs.is_null()) {
                (None, true) => {}
                (Some(ours), false) => {
                    for (key, value) in named(ours) {
                        let gap = (value - theirs[key].as_f64().unwrap()).abs();
                        assert!(
                            gap <= FEATURE_ABS,
                            "{name} candidate {i} {key}: {value} against {}",
                            theirs[key]
                        );
                        let entry = worst.entry(key).or_default();
                        *entry = entry.max(gap);
                    }
                }
                _ => panic!("{name} candidate {i}: scored {ours:?}, the release's {theirs}"),
            }
        }
    }
    eprintln!("chosen {chosen:?}; the largest gaps {worst:?}");
    // The cases choose other than the first, and the first.
    assert!(chosen.iter().any(|(_, i)| *i > 0));
    assert!(chosen.iter().any(|(_, i)| *i == 0));
}
