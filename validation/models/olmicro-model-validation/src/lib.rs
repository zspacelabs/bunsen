//! # Olmicro cross-check against `transformers`.
//!
//! Validates [`bunsen`]'s Olmicro (`kits::language::generation::olmo`)
//! against the checkpoints' own `transformers` remote code
//! (`OlmicroForCausalLM`), its greedy decodes in float32 and in bf16, of
//! every row ([`ROWS`]): the five sizes, 275M to 2.7B, and two training
//! checkpoints of each, its pretraining's and its midtraining's last, loaded
//! as the row's revisions (`olmicro-275m-base@stage1-step0161186`). Every
//! comparison runs bunsen through its decode state, a KV cache for the
//! full-attention layers under each [`KVCacheStorage`] and a state for each
//! linear one: a prefill, which runs the delta rule a chunk at a time, then
//! one step per token. The chunk checks run a prompt of several chunks first.
//! The bf16 checks run on `--features cuda`, bunsen in bf16 too.
//!
//! ## This crate hosts nothing
//!
//! The checkpoints come through bunsen's own pinned rows, fetched at run time
//! into the weights cache by the tests that read them (feature
//! **`checkpoints`**), which is off by default. No Olmicro file is committed:
//! the fixtures are ids, texts and logits
//! (`validation/tools/gen_olmicro_fixtures.py` writes them):
//!
//! - `testdata/transformers.json`: the float32 greedy decodes, of [`ROWS`];
//! - `testdata/transformers_chunks.json`: the float32 decodes after a prompt of
//!   several of the delta rule's chunks;
//! - `testdata/transformers_bf16.json`: the bf16 decodes, and how far
//!   `transformers`' own bf16 prefill logits are from its float32 ones;
//! - `testdata/tokenizer.json`: texts, and the ids the rows' tokenizer encodes
//!   them to.
//!
//! `cargo validate` (`validation/tools/validate`) runs this crate under a
//! profile (`validation/models.yml`). Every test of a model has the model's
//! id in its path (`greedy::olmicro_275m_base`, and a revision's with `__`
//! for its `@`: `greedy::olmicro_275m_base__stage1_step0161186`), which is
//! how a profile's filter keeps or drops it:
//!
//! ```sh
//! cd validation && cargo validate run --profile medium-core --crate olmicro
//! ```

#![cfg_attr(not(feature = "checkpoints"), allow(unused))]

use std::collections::BTreeMap;

use bunsen::{
    data::formats::LoadPolicy,
    kits::{
        language::generation::{
            driver::CachedLm,
            olmo::OlmoConstruct,
        },
        support::decoding::{
            CachedStep,
            StackedLm,
        },
    },
    ops::transformers::attention::KVCacheStorage,
    support::testing::{
        NamedTolerance,
        TensorRecord,
    },
};
use burn::{
    prelude::*,
    tensor::FloatDType,
};
use serde::Deserialize;

/// The rows the fixtures hold, in the order the tests run them: each size,
/// then its training checkpoints, its revisions.
pub const ROWS: [&str; 15] = [
    "olmicro-275m-base",
    "olmicro-450m-base",
    "olmicro-810m-base",
    "olmicro-1.4b-base",
    "olmicro-2.7b-base",
    "olmicro-275m-base@stage1-step0161186",
    "olmicro-275m-base@stage2-step0038147",
    "olmicro-450m-base@stage1-step0179814",
    "olmicro-450m-base@stage2-step0038147",
    "olmicro-810m-base@stage1-step0269926",
    "olmicro-810m-base@stage2-step0023842",
    "olmicro-1.4b-base@stage1-step0308433",
    "olmicro-1.4b-base@stage2-step0011921",
    "olmicro-2.7b-base@stage1-step0604266",
    "olmicro-2.7b-base@stage2-step0011921",
];

/// The fewest positions the chunk checks' prompt has: several of the delta
/// rule's chunks of 64.
pub const CHUNKS_MIN_POSITIONS: usize = 200;

/// Every [`KVCacheStorage`], [`Auto`](KVCacheStorage::Auto) first.
pub const STORAGES: [KVCacheStorage; 4] = [
    KVCacheStorage::Auto,
    KVCacheStorage::Concat,
    KVCacheStorage::PerLayer,
    KVCacheStorage::MultiLayer,
];

/// The top-1 minus top-2 logit under which a greedy step is a near-tie: two
/// float32 implementations may pick either token there.
pub const NEAR_TIE: f64 = 0.02;

/// The bf16 counterpart of [`NEAR_TIE`]: two bf16 implementations can each
/// be bf16's own error from float32, in opposite directions.
pub const BF16_NEAR_TIE: f64 = 0.5;

/// One greedy decode, through `transformers`' own cache.
#[derive(Debug, Deserialize)]
pub struct GreedyRecord {
    /// The prompt's ids.
    pub prompt_ids: Vec<i64>,
    /// The generated ids.
    pub ids: Vec<i64>,
    /// The generated text.
    pub text: String,
    /// Each step's top-1 minus top-2 logit.
    pub margins: Vec<f64>,
    /// The prefill's last-position logits, `[1, vocab]`.
    pub last_logits: TensorRecord,
    /// For a bf16 record, how far `transformers`' float32 prefill logits are
    /// from its bf16 ones: bf16's own error.
    #[serde(default)]
    pub f32_last_logits_max_abs: Option<f64>,
}

fn read<T: serde::de::DeserializeOwned>(name: &str) -> T {
    let path = format!("{}/testdata/{name}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {path}: {e}"))
}

/// Reads `testdata/transformers.json`, by row.
pub fn transformers_reference() -> BTreeMap<String, GreedyRecord> {
    read("transformers.json")
}

/// Reads `testdata/transformers_chunks.json`, by row.
pub fn transformers_chunks_reference() -> BTreeMap<String, GreedyRecord> {
    read("transformers_chunks.json")
}

/// Reads `testdata/transformers_bf16.json`, by row.
pub fn transformers_bf16_reference() -> BTreeMap<String, GreedyRecord> {
    read("transformers_bf16.json")
}

/// `testdata/tokenizer.json`: texts and their ids, by one row's tokenizer.
#[derive(Debug, Deserialize)]
pub struct TokenizerRecord {
    /// The row whose tokenizer encoded them.
    pub row: String,
    /// Texts, and the ids `transformers` encodes them to.
    pub encode: Vec<EncodeCase>,
}

/// One text and its ids.
#[derive(Debug, Deserialize)]
pub struct EncodeCase {
    /// The text.
    pub text: String,
    /// Its ids, no special tokens added.
    pub ids: Vec<i64>,
}

/// Reads `testdata/tokenizer.json`.
pub fn tokenizer_reference() -> TokenizerRecord {
    read("tokenizer.json")
}

/// The tolerance of bunsen's float32 prefill logits against `transformers`'
/// float32: relative `1e-2`, absolute `5e-3`.
pub const TRANSFORMERS_LOGITS: NamedTolerance =
    NamedTolerance::new("transformers logits", 1e-2, 5e-3);

pub use validation_support::weights_cache;

/// An Olmicro pretrained by name, in f32 at least: what the f32 suites hold
/// to `transformers` in f32.
pub fn load_construct(
    name: &str,
    device: &Device,
) -> std::sync::Arc<OlmoConstruct> {
    load_construct_with(name, device, LoadPolicy::min_precision(FloatDType::F32))
}

/// An Olmicro pretrained by name (a row, or a row's revision) under `policy`.
pub fn load_construct_with(
    name: &str,
    device: &Device,
    policy: LoadPolicy,
) -> std::sync::Arc<OlmoConstruct> {
    bunsen::kits::language::generation::olmo::pretrained::default_olmicro_factory()
        .expect("the olmo factory")
        .load_construct(name, &weights_cache(), device, policy)
        .unwrap_or_else(|e| panic!("load {name}: {e}"))
}

/// A bunsen cached decode: a prefill of `prompt`, then one step per token of
/// `fed`, through the model's decode state (the full-attention layers' KV
/// cache under `storage`, and the linear layers' states).
///
/// # Returns
/// The `[1, vocab]` logits after the prefill and after each step, one more
/// row than `fed` has tokens.
pub fn bunsen_decode(
    bundle: &OlmoConstruct,
    prompt: &[i64],
    fed: &[i64],
    storage: KVCacheStorage,
    device: &Device,
) -> Vec<Tensor<2>> {
    let model = &bundle.model;
    let total = prompt.len() + fed.len();
    let mut state = model.decode_state(1, total, storage, device);
    let tokens = |ids: &[i64]| {
        Tensor::<2, Int>::from_data(TensorData::new(ids.to_vec(), [1, ids.len()]), device)
    };
    let mut out = vec![model.prefill(model.embed(tokens(prompt)), &mut state)];
    for &id in fed {
        out.push(model.step(tokens(&[id]), &mut state));
    }
    assert_eq!(state.cache.pos(), total);
    out
}

/// The greedy token of `[1, vocab]` logits.
pub fn argmax(logits: &Tensor<2>) -> i64 {
    logits.clone().argmax(1).into_scalar::<i64>()
}

/// Holds `steps`, bunsen's decode fed `record`'s tokens, to it: the
/// prefill's logits within `tolerance` of `transformers`', and each step's
/// argmax its token, but where `transformers`' margin is under `near_tie`.
/// Returns how many near-ties parted them.
pub fn check_decode(
    what: &str,
    record: &GreedyRecord,
    steps: &[Tensor<2>],
    tolerance: NamedTolerance,
    near_tie: f64,
) -> usize {
    let error = record.last_logits.assert_matches(
        &format!("{what} prefill logits"),
        steps[0].clone(),
        tolerance,
    );
    let mut ties = 0;
    for (k, logits) in steps.iter().enumerate() {
        let got = argmax(logits);
        if got != record.ids[k] {
            assert!(
                record.margins[k] < near_tie,
                "{what}, step {k}: {got}, transformers {} by a margin of {}",
                record.ids[k],
                record.margins[k]
            );
            ties += 1;
        }
    }
    eprintln!(
        "{what}: prefill logits within {error}; {} of {} tokens agree ({ties} near-ties): {:?}",
        steps.len() - ties,
        steps.len(),
        record.text
    );
    ties
}

/// One test per row, each named for the row's test-path segment (`-` and
/// `.` as `_`, a revision's `@` as `__`), calling `$check` with the row.
#[macro_export]
macro_rules! row_tests {
    ($check:path) => {
        $crate::row_tests!(@ $check,
            olmicro_275m_base => "olmicro-275m-base",
            olmicro_450m_base => "olmicro-450m-base",
            olmicro_810m_base => "olmicro-810m-base",
            olmicro_1_4b_base => "olmicro-1.4b-base",
            olmicro_2_7b_base => "olmicro-2.7b-base",
            olmicro_275m_base__stage1_step0161186 => "olmicro-275m-base@stage1-step0161186",
            olmicro_275m_base__stage2_step0038147 => "olmicro-275m-base@stage2-step0038147",
            olmicro_450m_base__stage1_step0179814 => "olmicro-450m-base@stage1-step0179814",
            olmicro_450m_base__stage2_step0038147 => "olmicro-450m-base@stage2-step0038147",
            olmicro_810m_base__stage1_step0269926 => "olmicro-810m-base@stage1-step0269926",
            olmicro_810m_base__stage2_step0023842 => "olmicro-810m-base@stage2-step0023842",
            olmicro_1_4b_base__stage1_step0308433 => "olmicro-1.4b-base@stage1-step0308433",
            olmicro_1_4b_base__stage2_step0011921 => "olmicro-1.4b-base@stage2-step0011921",
            olmicro_2_7b_base__stage1_step0604266 => "olmicro-2.7b-base@stage1-step0604266",
            olmicro_2_7b_base__stage2_step0011921 => "olmicro-2.7b-base@stage2-step0011921",
        );
    };
    (@ $check:path, $($name:ident => $row:literal,)*) => {
        $(
            #[test]
            #[serial_test::serial]
            #[allow(non_snake_case)]
            fn $name() {
                $check($row);
            }
        )*
    };
}

/// Each row's prefab against its checkpoint's `config.json`, and each
/// revision's. Fetches the configs alone.
#[cfg(all(test, feature = "checkpoints"))]
mod prefabs;

/// bunsen's tokenizer against `transformers`'. Fetches the tokenizer files
/// alone.
#[cfg(all(test, feature = "checkpoints"))]
mod tokenizer;

/// bunsen's float32 greedy decodes against `transformers`', for every row.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod greedy;

/// bunsen's float32 decodes after a prompt of several chunks against
/// `transformers`'.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod chunks;

#[cfg(test)]
mod tests {
    use super::*;

    /// The fixtures are self-consistent: every fixture holds every row,
    /// every record's samples cover its shape, every decode ran its whole
    /// budget, each chunk prompt spans several chunks and ends inside one,
    /// and every bf16 record has bf16's own error.
    #[test]
    fn test_fixture_integrity() {
        let mut rows = ROWS.to_vec();
        rows.sort_unstable();
        for (fixture, chunks) in [
            (transformers_reference(), false),
            (transformers_chunks_reference(), true),
            (transformers_bf16_reference(), false),
        ] {
            assert_eq!(fixture.keys().map(String::as_str).collect::<Vec<_>>(), rows);
            for (row, record) in &fixture {
                assert_eq!(record.ids.len(), record.margins.len(), "{row}");
                assert_eq!(
                    record.last_logits.samples.len(),
                    record.last_logits.expected_samples(),
                    "{row}"
                );
                if chunks {
                    let n = record.prompt_ids.len();
                    assert!(n >= CHUNKS_MIN_POSITIONS && n % 64 != 0, "{row}: {n}");
                }
                if let Some(gap) = record.f32_last_logits_max_abs {
                    assert!(gap < BF16_NEAR_TIE * 4.0, "{row}: {gap}");
                }
            }
        }
        assert!(
            transformers_bf16_reference()
                .values()
                .all(|r| r.f32_last_logits_max_abs.is_some())
        );
        let tokenizer = tokenizer_reference();
        assert_eq!(tokenizer.row, ROWS[0]);
        assert!(!tokenizer.encode.is_empty());
    }
}
