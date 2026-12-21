pub(crate) use std::collections::BTreeMap;

pub(crate) use bunsen::{
    data::formats::LoadPolicy,
    kits::language::generation::hybrid_lm::{
        HybridLmConstruct,
        pretrained::default_olmicro_factory,
    },
    ops::transformers::attention::KVCacheStorage,
    support::testing::NamedTolerance,
};
pub(crate) use burn::{
    prelude::*,
    tensor::FloatDType,
};
pub(crate) use serde::Deserialize;
pub(crate) use validation_support::{
    lm::{
        EncodeCase,
        GreedyRecord,
        decode_through_state,
    },
    load_cached_construct,
    read_testdata,
};

/// The `test => "row"` pairs of [`ROWS`]: `olmicro_rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
#[macro_export]
macro_rules! olmicro_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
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
}
olmicro_rows!(
    /// The rows the fixtures hold, in the order the tests run them: each size,
    /// then its training checkpoints, its revisions.
    pub const ROWS
);

/// The fewest positions the chunk checks' prompt has: several of the delta
/// rule's chunks of 64.
pub const CHUNKS_MIN_POSITIONS: usize = 200;

/// The crate's committed fixture `testdata/lm_decoder/olmo/olmicro/{name}`.
pub(crate) fn read<T: serde::de::DeserializeOwned>(name: &str) -> T {
    read_testdata(
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/testdata/lm_decoder/olmo/olmicro"
        ),
        name,
    )
}

/// Reads `testdata/lm_decoder/olmo/olmicro/transformers.json`, by row.
pub fn transformers_reference() -> BTreeMap<String, GreedyRecord> {
    read("transformers.json")
}

/// Reads `testdata/lm_decoder/olmo/olmicro/transformers_chunks.json`, by row.
pub fn transformers_chunks_reference() -> BTreeMap<String, GreedyRecord> {
    read("transformers_chunks.json")
}

/// Reads `testdata/lm_decoder/olmo/olmicro/transformers_bf16.json`, by row.
pub fn transformers_bf16_reference() -> BTreeMap<String, GreedyRecord> {
    read("transformers_bf16.json")
}

/// `testdata/lm_decoder/olmo/olmicro/tokenizer.json`: texts and their ids, by
/// one row's tokenizer.
#[derive(Debug, Deserialize)]
pub struct TokenizerRecord {
    /// The row whose tokenizer encoded them.
    pub row: String,
    /// Texts, and the ids `transformers` encodes them to.
    pub encode: Vec<EncodeCase>,
}

/// Reads `testdata/lm_decoder/olmo/olmicro/tokenizer.json`.
pub fn tokenizer_reference() -> TokenizerRecord {
    read("tokenizer.json")
}

/// The tolerance of bunsen's float32 prefill logits against `transformers`'
/// float32, value by value: two float32 implementations of the model, summing
/// in their own orders, part by their rounding.
///
/// Its worst measurement on each backend and dtype is in the tolerance
/// ledger, `validation/tolerances.yml` (`olmicro` / `transformers logits`).
pub const TRANSFORMERS_LOGITS: NamedTolerance =
    NamedTolerance::new("transformers logits", 1e-2, 5e-3);

pub use validation_support::weights_cache;

/// An Olmicro pretrained by name, in f32 at least: what the f32 suites hold
/// to `transformers` in f32.
pub fn load_construct(
    name: &str,
    device: &Device,
) -> std::sync::Arc<HybridLmConstruct> {
    load_construct_with(name, device, LoadPolicy::min_precision(FloatDType::F32))
}

/// An Olmicro pretrained by name (a row, or a row's revision) under `policy`.
pub fn load_construct_with(
    name: &str,
    device: &Device,
    policy: LoadPolicy,
) -> std::sync::Arc<HybridLmConstruct> {
    load_cached_construct(&default_olmicro_factory(), name, device, policy)
}

/// A bunsen cached decode: a prefill of `prompt`, then one step per token of
/// `fed`, through the model's decode state (the full-attention layers' KV
/// cache under `storage`, and the linear layers' states).
///
/// # Returns
/// The `[1, vocab]` logits after the prefill and after each step, one more
/// row than `fed` has tokens.
pub fn bunsen_decode(
    bundle: &HybridLmConstruct,
    prompt: &[i64],
    fed: &[i64],
    storage: KVCacheStorage,
    device: &Device,
) -> Vec<Tensor<2>> {
    decode_through_state(&bundle.model, prompt, fed, storage, device)
}

#[cfg(test)]
mod tests {
    use validation_support::lm::BF16_NEAR_TIE;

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
                    assert!(
                        gap < BF16_NEAR_TIE.value.default_value() * 4.0,
                        "{row}: {gap}"
                    );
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
