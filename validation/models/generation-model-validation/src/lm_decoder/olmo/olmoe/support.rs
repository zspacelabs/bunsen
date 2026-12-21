pub(crate) use std::collections::BTreeMap;

pub(crate) use bunsen::{
    data::formats::LoadPolicy,
    kits::language::generation::attention_lm::{
        AttentionLmConstruct,
        pretrained::default_olmoe_factory,
    },
    ops::transformers::attention::KVCacheStorage,
    support::testing::{
        NamedTolerance,
        TensorRecord,
    },
};
pub(crate) use burn::{
    prelude::*,
    tensor::FloatDType,
};
pub(crate) use serde::Deserialize;
pub(crate) use validation_support::{
    chat::TemplateCase,
    lm::{
        EncodeCase,
        GreedyRecord,
        decode_through_state,
    },
    load_cached_construct,
    read_testdata,
};

/// The `test => "row"` pairs of [`F32_ROWS`]: `f32_rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! f32_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            olmoe_1b_7b_0125 => "olmoe-1b-7b-0125",
        );
    };
}
f32_rows!(
    /// The rows `testdata/lm_decoder/olmo/olmoe/transformers.json` holds: the float32 decodes, on the
    /// CPU.
    pub const F32_ROWS
);

/// The `test => "row"` pairs of [`BF16_ROWS`]: `olmoe_bf16_rows!(check)` writes
/// a test of each row ([`validation_support::row_tests!`]).
#[macro_export]
macro_rules! olmoe_bf16_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            olmoe_1b_7b_0924 => "olmoe-1b-7b-0924",
            olmoe_1b_7b_0125_instruct => "olmoe-1b-7b-0125-instruct",
        );
    };
}
olmoe_bf16_rows!(
    /// The rows `testdata/lm_decoder/olmo/olmoe/transformers_bf16.json` holds: the bf16 decodes, on
    /// CUDA.
    pub const BF16_ROWS
);

/// The `test => "row"` pairs of [`SLICE_ROWS`]: `slice_rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! slice_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            olmoe_1b_7b_0924 => "olmoe-1b-7b-0924",
        );
    };
}
slice_rows!(
    /// The rows `testdata/lm_decoder/olmo/olmoe/transformers_slice.json` holds: the float32 slices.
    pub const SLICE_ROWS
);

/// The layers a slice keeps, from the first: 19.5 GiB of float32 weights
/// with the embedding and the head, under a 24 GiB card.
pub const SLICE_LAYERS: usize = 12;

/// The `test => "row"` pairs of [`TOKENIZER_ROWS`]: `tokenizer_rows!(check)`
/// writes a test of each row ([`validation_support::row_tests!`]).
macro_rules! tokenizer_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            olmoe_1b_7b_0924 => "olmoe-1b-7b-0924",
            olmoe_1b_7b_0125 => "olmoe-1b-7b-0125",
        );
    };
}
tokenizer_rows!(
    /// The rows whose tokenizers `testdata/lm_decoder/olmo/olmoe/tokenizer.json` holds: one of each
    /// release, which name ids 0 and 50279 apart.
    pub const TOKENIZER_ROWS
);

/// The `test => "row"` pairs of [`CHAT_ROWS`]: `chat_rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! chat_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            template_0924 => "olmoe-1b-7b-0924-instruct",
            template_0125 => "olmoe-1b-7b-0125-instruct",
        );
    };
}
chat_rows!(
    /// The rows `testdata/lm_decoder/olmo/olmoe/chat.json` holds: one of each chat template, 0924's
    /// (its SFT's too) and 0125's (its DPO's too), Tulu's.
    pub const CHAT_ROWS
);

/// The `test => "row"` pairs of [`HEADER_ROWS`]: `header_rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! header_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            olmoe_1b_7b_0924_sft => "olmoe-1b-7b-0924-sft",
            olmoe_1b_7b_0924_instruct => "olmoe-1b-7b-0924-instruct",
            olmoe_1b_7b_0125_dpo => "olmoe-1b-7b-0125-dpo",
        );
    };
}
header_rows!(
    /// The rows checked from their checkpoints' headers alone.
    pub const HEADER_ROWS
);

/// The most a bf16 record's own error (`f32_last_logits_max_abs`) may be,
/// for its fixture to be sane. A bf16 run of a real `OLMoE` flips experts:
/// over the fixtures' prompt, `transformers`' own bf16 run chooses other
/// experts than its float32 one for 7 token-layers of the 0924 base, its
/// prefill's logits 0.09 from float32's, and for 18 of the 0125 Instruct,
/// 2.42 from them, of logits up to about 11.5. A near-tie of the router's
/// can flip an expert, as [`BF16_NEAR_TIE`](validation_support::lm::BF16_NEAR_TIE)
/// allows.
pub const BF16_OWN_ERROR_BOUND: f64 = 4.0;

/// One slice: a model's first layers over a prompt.
#[derive(Debug, Deserialize)]
pub struct SliceRecord {
    /// The prompt's ids.
    pub prompt_ids: Vec<i64>,
    /// The layers the slice keeps, from the first.
    pub layers: usize,
    /// The last of them's output, before the final norm, `[1, ids, width]`.
    pub hidden: TensorRecord,
}

/// The crate's committed fixture `testdata/lm_decoder/olmo/olmoe/{name}`.
pub(crate) fn read<T: serde::de::DeserializeOwned>(name: &str) -> T {
    read_testdata(
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/testdata/lm_decoder/olmo/olmoe"
        ),
        name,
    )
}

/// Reads `testdata/lm_decoder/olmo/olmoe/transformers.json`, by row.
pub fn transformers_reference() -> BTreeMap<String, GreedyRecord> {
    read("transformers.json")
}

/// Reads `testdata/lm_decoder/olmo/olmoe/transformers_bf16.json`, by row.
pub fn transformers_bf16_reference() -> BTreeMap<String, GreedyRecord> {
    read("transformers_bf16.json")
}

/// Reads `testdata/lm_decoder/olmo/olmoe/transformers_slice.json`, by row.
pub fn transformers_slice_reference() -> BTreeMap<String, SliceRecord> {
    read("transformers_slice.json")
}

/// One row of `testdata/lm_decoder/olmo/olmoe/chat.json`.
#[derive(Debug, Deserialize)]
pub struct ChatRecord {
    /// Its renders.
    pub templates: Vec<TemplateCase>,
}

/// Reads `testdata/lm_decoder/olmo/olmoe/chat.json`, by row.
pub fn chat_reference() -> BTreeMap<String, ChatRecord> {
    read("chat.json")
}

/// Reads `testdata/lm_decoder/olmo/olmoe/tokenizer.json`: by row, texts and
/// their ids.
pub fn tokenizer_reference() -> BTreeMap<String, Vec<EncodeCase>> {
    read("tokenizer.json")
}

/// The tolerance of bunsen's float32 prefill logits against `transformers`'
/// float32, value by value: two float32 implementations of the model, summing
/// in their own orders, part by their rounding.
///
/// The row it holds is checked on the CPU (pinned to `flex`): it is measured
/// on a run there (`cpu-large`).
///
/// Its worst measurement on each backend and dtype is in the tolerance
/// ledger, `validation/tolerances.yml` (`olmoe` / `transformers logits`).
pub const TRANSFORMERS_LOGITS: NamedTolerance =
    NamedTolerance::new("transformers logits", 1e-2, 5e-3);

/// The tolerance of a float32 slice's output (the hidden states after its
/// first layers) against `transformers`' float32, as the Qwen3.5 slice's.
///
/// Its worst measurement on each backend and dtype is in the tolerance
/// ledger, `validation/tolerances.yml` (`olmoe` / `slice hidden`).
pub const SLICE_HIDDEN: NamedTolerance = NamedTolerance::new("slice hidden", 1e-2, 1e-2);

pub use validation_support::weights_cache;

/// An `OLMoE` pretrained by name, in f32 at least: what the f32 suites hold
/// to `transformers` in f32.
pub fn load_construct(
    name: &str,
    device: &Device,
) -> std::sync::Arc<AttentionLmConstruct> {
    load_construct_with(name, device, LoadPolicy::min_precision(FloatDType::F32))
}

/// An `OLMoE` pretrained by name under `policy`.
pub fn load_construct_with(
    name: &str,
    device: &Device,
    policy: LoadPolicy,
) -> std::sync::Arc<AttentionLmConstruct> {
    load_cached_construct(&default_olmoe_factory(), name, device, policy)
}

/// A bunsen cached decode: a prefill of `prompt`, then one step per token of
/// `fed`, through the model's KV cache under `storage`.
///
/// # Returns
/// The `[1, vocab]` logits after the prefill and after each step, one more
/// row than `fed` has tokens.
pub fn bunsen_decode(
    bundle: &AttentionLmConstruct,
    prompt: &[i64],
    fed: &[i64],
    storage: KVCacheStorage,
    device: &Device,
) -> Vec<Tensor<2>> {
    decode_through_state(&bundle.model, prompt, fed, storage, device)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fixtures are self-consistent: each holds its rows, every
    /// record's samples cover its shape, every decode ran its whole budget,
    /// every bf16 record has bf16's own error, and each slice is
    /// [`SLICE_LAYERS`] deep.
    #[test]
    fn test_fixture_integrity() {
        for (fixture, rows) in [
            (transformers_reference(), F32_ROWS),
            (transformers_bf16_reference(), BF16_ROWS),
        ] {
            let mut rows = rows.to_vec();
            rows.sort_unstable();
            assert_eq!(fixture.keys().map(String::as_str).collect::<Vec<_>>(), rows);
            for (row, record) in &fixture {
                assert_eq!(record.ids.len(), record.margins.len(), "{row}");
                assert_eq!(
                    record.last_logits.samples.len(),
                    record.last_logits.expected_samples(),
                    "{row}"
                );
                if let Some(gap) = record.f32_last_logits_max_abs {
                    assert!(gap < BF16_OWN_ERROR_BOUND, "{row}: {gap}");
                }
            }
        }
        assert!(
            transformers_bf16_reference()
                .values()
                .all(|r| r.f32_last_logits_max_abs.is_some())
        );
        let slices = transformers_slice_reference();
        assert_eq!(
            slices.keys().map(String::as_str).collect::<Vec<_>>(),
            SLICE_ROWS
        );
        assert!(slices.values().all(|s| s.layers == SLICE_LAYERS));
        let tokenizer = tokenizer_reference();
        let mut rows = TOKENIZER_ROWS.to_vec();
        rows.sort_unstable();
        assert_eq!(
            tokenizer.keys().map(String::as_str).collect::<Vec<_>>(),
            rows
        );
        assert!(tokenizer.values().all(|cases| !cases.is_empty()));
        let chat = chat_reference();
        let mut rows = CHAT_ROWS.to_vec();
        rows.sort_unstable();
        assert_eq!(chat.keys().map(String::as_str).collect::<Vec<_>>(), rows);
        assert!(chat.values().all(|c| c.templates.len() == 8));
    }
}
