//! # The release master against `_master_audio`
//!
//! [`caramel_release_master`] against
//! `testdata/mastering/caramel.safetensors`, written once by
//! `validation/tools/gen_caramel2_post_fixtures.py`: caramel.py's own
//! `_master_audio`, run with `ffmpeg` hidden from its `PATH` (no Opus round
//! trip), over speech-like takes at 48 and 24 kHz, a take shorter than a
//! gating block, a click train the limiter holds down, a take just under the
//! release's 0.001 peak (returned as it is), one at it, and silence. Nothing
//! here runs Python.

use alloc::collections::BTreeMap;
use std::fs;

use safetensors::{
    Dtype,
    SafeTensors,
};

use super::*;
use crate::support::testing::testdata;

/// The most a mastered sample may stray from the release's, relative to the
/// largest sample of its output: room for another platform's `sin`, `cos`,
/// `pow`, `log10` and `exp`, a last bit of `f32` either way. Measured
/// (2026-12-23, `x86_64` Linux): 0 (bit-equal) for every case.
const OUTPUT_REL: f64 = 1e-6;

/// The fixture: its bytes and `__metadata__`.
struct MasterFixture {
    bytes: Vec<u8>,
    metadata: BTreeMap<String, String>,
}

impl MasterFixture {
    fn load() -> Self {
        let path = testdata!("mastering/caramel.safetensors");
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

/// Every case through the release master is `_master_audio`'s output: the
/// mastered ones within [`OUTPUT_REL`], the ones under the release's peak
/// returned as they are, to the bit. The cases reach one, two and three
/// passes, the limiter, the ceiling scale, and both sides of the peak.
#[test]
fn test_release_master_matches_master_audio() {
    let fixture = MasterFixture::load();
    let master = caramel_release_master();
    let cases: BTreeMap<String, serde_json::Value> =
        serde_json::from_str(&fixture.metadata["cases"]).unwrap();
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
        let got = master.apply(&x, rate);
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

/// The release master's name and steps.
#[test]
fn test_release_master() {
    let master = caramel_release_master();
    assert_eq!(master.name, CARAMEL_RELEASE_MASTER);
    assert_eq!(master.min_peak, 0.001);
    assert_eq!(master.steps.len(), 3);
    master.try_check(48_000).unwrap();
}
