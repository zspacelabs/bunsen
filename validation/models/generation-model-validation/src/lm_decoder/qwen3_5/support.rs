pub(crate) use std::collections::BTreeMap;

pub(crate) use bunsen::{
    data::formats::LoadPolicy,
    kits::language::generation::hybrid_lm::{
        HybridLmConstruct,
        pretrained::default_qwen3_5_factory,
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
    chat::{
        SessionRecord,
        TemplateCase,
    },
    lm::{
        EncodeCase,
        GreedyRecord,
        decode_through_state,
    },
    load_cached_construct,
    read_testdata,
};

/// The `test => "row"` pairs of [`ROWS`]: `rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            qwen3_5_0_8b => "qwen3.5-0.8b",
            qwen3_5_2b => "qwen3.5-2b",
            qwen3_5_4b => "qwen3.5-4b",
        );
    };
}
rows!(
    /// The rows `testdata/lm_decoder/qwen3_5/transformers.json` and `transformers_chunks.json` hold,
    /// in the order the tests run them.
    pub const ROWS
);

/// The `test => "row"` pairs of [`BF16_ROWS`]: `qwen3_5_bf16_rows!(check)`
/// writes a test of each row ([`validation_support::row_tests!`]).
#[macro_export]
macro_rules! qwen3_5_bf16_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            qwen3_5_9b => "qwen3.5-9b",
        );
    };
}
qwen3_5_bf16_rows!(
    /// The rows held to `transformers` in bf16 on CUDA alone: those too large
    /// for a float32 run on a 24 GB device.
    pub const BF16_ROWS
);

/// The `test => "row"` pairs of [`SLICE_ROWS`]: `slice_rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! slice_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            qwen3_5_35b_a3b => "qwen3.5-35b-a3b",
        );
    };
}
slice_rows!(
    /// The rows `testdata/lm_decoder/qwen3_5/transformers_slice.json` holds: the mixtures of
    /// experts no device holds whole, checked by their first layers alone
    /// (`slice::`).
    pub const SLICE_ROWS
);

/// The fewest positions the chunk checks' prompt has: several of the delta
/// rule's chunks of 64.
pub const CHUNKS_MIN_POSITIONS: usize = 200;

/// The crate's committed fixture `testdata/lm_decoder/qwen3_5/{name}`.
pub(crate) fn read<T: serde::de::DeserializeOwned>(name: &str) -> T {
    read_testdata(
        concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/lm_decoder/qwen3_5"),
        name,
    )
}

/// Reads `testdata/lm_decoder/qwen3_5/transformers.json`, by row.
pub fn transformers_reference() -> BTreeMap<String, GreedyRecord> {
    read("transformers.json")
}

/// Reads `testdata/lm_decoder/qwen3_5/transformers_chunks.json`, by row.
pub fn transformers_chunks_reference() -> BTreeMap<String, GreedyRecord> {
    read("transformers_chunks.json")
}

/// Reads `testdata/lm_decoder/qwen3_5/transformers_bf16.json`, by row.
pub fn transformers_bf16_reference() -> BTreeMap<String, GreedyRecord> {
    read("transformers_bf16.json")
}

/// One row's entry in `testdata/lm_decoder/qwen3_5/transformers_slice.json`:
/// its first layers alone, run by `transformers` in float32.
#[derive(Debug, Deserialize)]
pub struct SliceRecord {
    /// The prompt's ids.
    pub prompt_ids: Vec<i64>,
    /// The layers the slice keeps, from the first.
    pub layers: usize,
    /// The last of them's output, before the final norm, `[1, ids, width]`.
    pub hidden: TensorRecord,
}

/// Reads `testdata/lm_decoder/qwen3_5/transformers_slice.json`, by row.
pub fn transformers_slice_reference() -> BTreeMap<String, SliceRecord> {
    read("transformers_slice.json")
}

/// The `test => "row"` pairs of [`CHAT_ROWS`]: `chat_rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! chat_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            qwen3_5_0_8b => "qwen3.5-0.8b",
            qwen3_5_4b => "qwen3.5-4b",
            qwen3_5_0_8b_base => "qwen3.5-0.8b-base",
        );
    };
}
chat_rows!(
    /// The rows `testdata/lm_decoder/qwen3_5/chat.json` holds: one of each chat template (the
    /// 0.8B's, which the 2B shares, and the 4B's, which the 9B and 27B share),
    /// and the `-base` rows' tokenizer.
    pub const CHAT_ROWS
);

/// The `test => "row"` pairs of [`SESSION_ROWS`]: `session_rows!(check)` writes
/// a test of each row ([`validation_support::row_tests!`]).
macro_rules! session_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            qwen3_5_0_8b => "qwen3.5-0.8b",
        );
    };
}
session_rows!(
    /// The rows `testdata/lm_decoder/qwen3_5/chat_replies.json` holds.
    pub const SESSION_ROWS
);

/// One row of `testdata/lm_decoder/qwen3_5/chat.json`.
#[derive(Debug, Deserialize)]
pub struct ChatRecord {
    /// Texts, and the ids `transformers` encodes them to.
    pub encode: Vec<EncodeCase>,
    /// Conversations rendered and encoded; none for a `-base` row.
    pub templates: Vec<TemplateCase>,
}

/// Reads `testdata/lm_decoder/qwen3_5/chat.json`, by row.
pub fn chat_reference() -> BTreeMap<String, ChatRecord> {
    read("chat.json")
}

/// Reads `testdata/lm_decoder/qwen3_5/chat_replies.json`, by row.
pub fn chat_replies_reference() -> BTreeMap<String, Vec<SessionRecord>> {
    read("chat_replies.json")
}

/// The tolerance of bunsen's float32 prefill logits against `transformers`'
/// float32, value by value: two float32 implementations of the model, summing
/// in their own orders, part by their rounding.
///
/// Its worst measurement on each backend and dtype is in the tolerance
/// ledger, `validation/tolerances.yml` (`qwen3-5` / `transformers logits`).
pub const TRANSFORMERS_LOGITS: NamedTolerance =
    NamedTolerance::new("transformers logits", 1e-2, 5e-3);

/// The tolerance of a float32 slice's hidden states (after its first
/// layers) against `transformers`' float32.
///
/// Its worst measurement on each backend and dtype is in the tolerance
/// ledger, `validation/tolerances.yml` (`qwen3-5` / `slice hidden`).
pub const SLICE_HIDDEN: NamedTolerance = NamedTolerance::new("slice hidden", 1e-2, 1e-2);

pub use validation_support::weights_cache;

/// A Qwen3.5 pretrained by name, in f32 at least: what the f32 suites hold
/// to `transformers` in f32.
pub fn load_construct(
    name: &str,
    device: &Device,
) -> std::sync::Arc<HybridLmConstruct> {
    load_construct_with(name, device, LoadPolicy::min_precision(FloatDType::F32))
}

/// A Qwen3.5 pretrained by name under `policy`.
pub fn load_construct_with(
    name: &str,
    device: &Device,
    policy: LoadPolicy,
) -> std::sync::Arc<HybridLmConstruct> {
    load_cached_construct(&default_qwen3_5_factory(), name, device, policy)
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

    /// The fixtures are self-consistent: every record's samples cover its
    /// shape, every decode ran its whole budget, and each chunk prompt spans
    /// several chunks and ends inside one.
    #[test]
    fn test_fixture_integrity() {
        let slices = transformers_slice_reference();
        assert_eq!(
            slices.keys().map(String::as_str).collect::<Vec<_>>(),
            SLICE_ROWS
        );
        for (row, record) in &slices {
            assert_eq!(
                record.hidden.shape[..2],
                [1, record.prompt_ids.len()],
                "{row}"
            );
            assert_eq!(
                record.hidden.samples.len(),
                record.hidden.expected_samples(),
                "{row}"
            );
        }

        for (fixture, chunks) in [
            (transformers_reference(), false),
            (transformers_chunks_reference(), true),
        ] {
            let mut rows = ROWS.to_vec();
            rows.sort_unstable();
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
            }
        }
        let bf16 = transformers_bf16_reference();
        assert_eq!(
            bf16.keys().map(String::as_str).collect::<Vec<_>>(),
            BF16_ROWS
        );
        for (row, record) in &bf16 {
            let gap = record.f32_last_logits_max_abs.expect("bf16's own error");
            assert!(
                gap < BF16_NEAR_TIE.value.default_value() * 4.0,
                "{row}: {gap}"
            );
        }
        let chat = chat_reference();
        let mut rows = CHAT_ROWS.to_vec();
        rows.sort_unstable();
        assert_eq!(chat.keys().map(String::as_str).collect::<Vec<_>>(), rows);
        for (row, record) in &chat {
            assert!(!record.encode.is_empty(), "{row}");
            assert_eq!(record.templates.is_empty(), row.ends_with("-base"), "{row}");
        }
        let replies = chat_replies_reference();
        assert_eq!(
            replies.keys().map(String::as_str).collect::<Vec<_>>(),
            SESSION_ROWS
        );
        for (row, sessions) in &replies {
            for session in sessions {
                for reply in &session.replies {
                    assert_eq!(reply.ids.len(), reply.margins.len(), "{row}");
                    assert!(reply.ids.len() <= session.budget, "{row}");
                }
            }
        }
    }
}
