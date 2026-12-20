pub(crate) use std::collections::BTreeMap;

pub(crate) use bunsen::{
    data::formats::LoadPolicy,
    kits::language::decision::laya::{
        LayaConstruct,
        LayaQuestion,
    },
    support::testing::TensorRecord,
};
pub(crate) use burn::{
    prelude::*,
    tensor::FloatDType,
};
pub(crate) use serde::Deserialize;

/// The `test => "row"` pairs of [`ROWS`]: `rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            laya => "laya",
            laya_multilingual => "laya-multilingual",
            laya_typed_decisions => "laya-typed-decisions",
        );
    };
}
rows!(
    /// The rows `testdata/laya/laya/upstream.json` holds.
    pub const ROWS
);

/// One row of `testdata/laya/laya/upstream.json`.
#[derive(Debug, Deserialize)]
pub struct RowRecord {
    /// Its cases.
    pub cases: Vec<CaseRecord>,
}

/// A state, the questions asked about it, and upstream's answers.
#[derive(Debug, Deserialize)]
pub struct CaseRecord {
    /// The state.
    pub state: String,
    /// The questions, in bunsen's schema.
    pub questions: Vec<LayaQuestion>,
    /// Upstream's computation for each question, run alone.
    pub prompts: Vec<PromptRecord>,
}

/// What upstream computes for one question.
#[derive(Debug, Deserialize)]
pub struct PromptRecord {
    /// `build_sequence`'s prompt.
    pub ids: Vec<i64>,
    /// Its options' `[MASK]` positions.
    pub markers: Vec<usize>,
    /// The encoder's last hidden state at the first token and each marker,
    /// `[1 + options, d]`.
    pub encoder: TensorRecord,
    /// The scorer's logits at the markers.
    pub logits: Vec<f64>,
    /// The act head's logits.
    pub act_logits: Vec<f64>,
    /// The calibrated probabilities.
    pub probabilities: Vec<f64>,
    /// The act head's probability of its first act.
    pub act_probability: f64,
}

/// Reads `testdata/laya/laya/upstream.json`, by row.
pub fn upstream_reference() -> BTreeMap<String, RowRecord> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/testdata/laya/laya/upstream.json"
    );
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {path}: {e}"))
}

pub use validation_support::weights_cache;

/// A Laya pretrained by name, in f32 at least: what the checks hold to
/// upstream's f32.
pub fn load_construct(
    name: &str,
    device: &Device,
) -> std::sync::Arc<LayaConstruct> {
    bunsen::kits::language::decision::laya::pretrained::default_laya_factory()
        .load_construct(
            name,
            &weights_cache(),
            device,
            LoadPolicy::min_precision(FloatDType::F32),
        )
        .unwrap_or_else(|e| panic!("load {name}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every row is there, each question with its prompt, its markers inside
    /// its ids, and a distribution over its options.
    #[test]
    fn test_fixture_integrity() {
        let fixture = upstream_reference();
        assert_eq!(fixture.keys().map(String::as_str).collect::<Vec<_>>(), ROWS);
        for (row, record) in &fixture {
            assert!(!record.cases.is_empty(), "{row}");
            for case in &record.cases {
                assert_eq!(case.questions.len(), case.prompts.len(), "{row}");
                for (q, p) in case.questions.iter().zip(&case.prompts) {
                    let k = q.rendered_options().len();
                    assert_eq!(p.markers.len(), k, "{row}: {}", q.question);
                    assert!(p.markers.iter().all(|&m| m < p.ids.len()), "{row}");
                    assert_eq!(p.logits.len(), k, "{row}");
                    let sum: f64 = p.probabilities.iter().sum();
                    assert!((sum - 1.0).abs() < 1e-9, "{row}: {sum}");
                    assert_eq!(p.encoder.shape[0], 1 + k, "{row}");
                    assert_eq!(
                        p.encoder.samples.len(),
                        p.encoder.expected_samples(),
                        "{row}"
                    );
                }
            }
        }
    }
}
