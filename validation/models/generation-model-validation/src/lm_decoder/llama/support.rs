pub(crate) use std::collections::BTreeMap;

pub(crate) use bunsen::{
    data::formats::LoadPolicy,
    kits::language::generation::attention_lm::{
        AttentionLmConstruct,
        pretrained::default_llama_factory,
    },
    ops::transformers::attention::KVCacheStorage,
    support::testing::{
        NamedTolerance,
        TestBackend,
    },
};
pub(crate) use burn::{
    prelude::*,
    tensor::FloatDType,
};
pub(crate) use serde::Deserialize;
pub(crate) use time::OffsetDateTime;
pub(crate) use validation_support::{
    chat::{
        SessionRecord,
        TemplateCase,
    },
    lm::{
        EncodeCase,
        GreedyRecord,
        decode_through_kv_cache,
    },
    load_cached_construct,
    read_testdata,
};

/// The `test => "row"` pairs of [`ROWS`]: `rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            llama_3_2_1b => "llama-3.2-1b",
            llama_3_2_1b_instruct => "llama-3.2-1b-instruct",
            llama_3_2_3b_instruct => "llama-3.2-3b-instruct",
            llama_guard_3_1b => "llama-guard-3-1b",
            /// Llama 2 7B on the CPU: stored in f16, it loads in f32 (27 GB), past a
            /// 24 GB device.
            llama_2_7b_chat => "llama-2-7b-chat",
        );
    };
}
rows!(
    /// The rows `testdata/lm_decoder/llama/transformers.json` holds.
    pub const ROWS
);

/// The `test => "row"` pairs of [`SMOKE_ROWS`]: `smoke_rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! smoke_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            llama_2_13b_chat => "llama-2-13b-chat",
        );
    };
}
smoke_rows!(
    /// The rows `testdata/lm_decoder/llama/transformers_smoke.json` holds: those too large for a
    /// device in float32 and for bf16 (stored in f16, which bunsen widens), each
    /// checked on the CPU by a `load` and a `smoke` check (`large::`).
    pub const SMOKE_ROWS
);

/// The `test => "row"` pairs of [`BF16_ROWS`]: `llama_bf16_rows!(check)` writes
/// a test of each row ([`validation_support::row_tests!`]).
#[macro_export]
macro_rules! llama_bf16_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            llama_3_8b_instruct => "llama-3-8b-instruct",
            llama_3_1_8b_instruct => "llama-3.1-8b-instruct",
            llama_guard_3_8b => "llama-guard-3-8b",
        );
    };
}
llama_bf16_rows!(
    /// The rows held to `transformers` in bf16 on CUDA alone: those too large
    /// for a float32 run on a 24 GB device.
    pub const BF16_ROWS
);

/// The `test => "row"` pairs of [`CHAT_ROWS`]: `chat_rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! chat_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            llama_3_2_1b_instruct => "llama-3.2-1b-instruct",
            llama_guard_3_1b => "llama-guard-3-1b",
            llama_3_8b_instruct => "llama-3-8b-instruct",
            llama_3_1_8b_instruct => "llama-3.1-8b-instruct",
            llama_guard_3_8b => "llama-guard-3-8b",
            llama_2_7b_chat => "llama-2-7b-chat",
        );
    };
}
chat_rows!(
    /// The rows `testdata/lm_decoder/llama/chat.json` holds: every chat template.
    pub const CHAT_ROWS
);

/// The `test => "row"` pairs of [`SESSION_ROWS`]: `session_rows!(check)` writes
/// a test of each row ([`validation_support::row_tests!`]).
macro_rules! session_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            llama_3_2_1b_instruct => "llama-3.2-1b-instruct",
            llama_guard_3_1b => "llama-guard-3-1b",
        );
    };
}
session_rows!(
    /// The rows `testdata/lm_decoder/llama/chat_replies.json` holds: the chat rows a 24 GB device
    /// runs in float32.
    pub const SESSION_ROWS
);

/// The id every prompt of `row` opens with: Llama 3's `<|begin_of_text|>`, or
/// Llama 2's `<s>`.
pub fn begin_of_text(row: &str) -> i64 {
    if is_llama_2(row) { 1 } else { 128_000 }
}

/// The token that ends a turn of `row`, which its stop tokens include: Llama
/// 3's `<|eot_id|>`, or Llama 2's `</s>`.
pub fn end_of_turn(row: &str) -> &'static str {
    if is_llama_2(row) {
        "</s>"
    } else {
        "<|eot_id|>"
    }
}

/// Whether `row` is a Llama 2's.
pub(crate) fn is_llama_2(row: &str) -> bool {
    row.starts_with("llama-2-")
}

/// The time every chat template renders at: `transformers` given it as
/// `strftime_now`, bunsen through
/// [`ChatTemplate::with_now`](bunsen_tool::language::chat::ChatTemplate::with_now). Its
/// date is not a template's own fallback ("26 Jul 2024"), so a render that
/// ignored it would show.
pub fn now() -> OffsetDateTime {
    time::Date::from_calendar_date(2025, time::Month::March, 14)
        .unwrap()
        .with_hms(9, 26, 53)
        .unwrap()
        .assume_utc()
}

/// The positions a validation cache allocates up front, and grows by: small,
/// so that every decode here grows its cache several times.
pub const CACHE_CHUNK: usize = 64;

/// The crate's committed fixture `testdata/lm_decoder/llama/{name}`.
pub(crate) fn read<T: serde::de::DeserializeOwned>(name: &str) -> T {
    read_testdata(
        concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/lm_decoder/llama"),
        name,
    )
}

/// Reads `testdata/lm_decoder/llama/transformers.json`, by row.
pub fn transformers_reference() -> BTreeMap<String, GreedyRecord> {
    read("transformers.json")
}

/// Reads `testdata/lm_decoder/llama/transformers_smoke.json`, by row.
pub fn transformers_smoke_reference() -> BTreeMap<String, GreedyRecord> {
    read("transformers_smoke.json")
}

/// Reads `testdata/lm_decoder/llama/transformers_bf16.json`, by row.
pub fn transformers_bf16_reference() -> BTreeMap<String, GreedyRecord> {
    read("transformers_bf16.json")
}

/// One row of `testdata/lm_decoder/llama/chat.json`.
#[derive(Debug, Deserialize)]
pub struct ChatRecord {
    /// Texts, and the ids `transformers` encodes them to.
    pub encode: Vec<EncodeCase>,
    /// Conversations rendered and encoded.
    pub templates: Vec<TemplateCase>,
    /// Whether the row's template read each message's content as parts.
    pub content_parts: bool,
    /// The time the templates rendered at, as Python's `isoformat` writes it.
    pub now: String,
}

/// Reads `testdata/lm_decoder/llama/chat.json`, by row.
pub fn chat_reference() -> BTreeMap<String, ChatRecord> {
    read("chat.json")
}

/// Reads `testdata/lm_decoder/llama/chat_replies.json`, by row.
pub fn chat_replies_reference() -> BTreeMap<String, Vec<SessionRecord>> {
    read("chat_replies.json")
}

/// The tolerance of bunsen's float32 prefill logits against `transformers`'
/// float32, value by value: two float32 implementations of the model, summing
/// in their own orders, part by their rounding.
///
/// CUDA, whose TF32 matmuls keep 10 bits of significand, has a looser
/// absolute part of its own.
///
/// Its worst measurement on each backend and dtype is in the tolerance
/// ledger, `validation/tolerances.yml` (`llama` / `transformers logits`).
pub const TRANSFORMERS_LOGITS: NamedTolerance = NamedTolerance::new(
    "transformers logits",
    1e-2,
    5e-3,
)
.on_backend(TestBackend::Cuda, 1e-2, 5e-2);

pub use validation_support::weights_cache;

/// A Llama pretrained by name, in f32 at least: what the f32 suites hold to
/// `transformers` in f32.
pub fn load_construct(
    name: &str,
    device: &Device,
) -> std::sync::Arc<AttentionLmConstruct> {
    load_construct_with(name, device, LoadPolicy::min_precision(FloatDType::F32))
}

/// A Llama pretrained by name under `policy`.
pub fn load_construct_with(
    name: &str,
    device: &Device,
    policy: LoadPolicy,
) -> std::sync::Arc<AttentionLmConstruct> {
    load_cached_construct(&default_llama_factory(), name, device, policy)
}

/// A bunsen cached decode: a prefill of `prompt`, then one step per token
/// of `fed`, through the model's cache under `storage`, starting at
/// [`CACHE_CHUNK`] positions and growing by as many.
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
    decode_through_kv_cache(&bundle.model, prompt, fed, storage, CACHE_CHUNK, device).0
}

#[cfg(test)]
mod tests {
    use validation_support::lm::BF16_NEAR_TIE;

    use super::*;
    use crate::mllama::mllama::{
        self,
        IMAGE_TOKEN,
        VISION_ROWS,
        transformers_vision_reference,
    };

    /// The fixtures are self-consistent, Llama 3.2 Vision's
    /// ([`mllama`](crate::mllama::mllama)'s) with them: every record's samples
    /// cover its shape, every decode ran its whole budget from its first id
    /// ([`begin_of_text`]),
    /// every bf16 record's own error is bounded, every chat row rendered at
    /// [`now`], and every reply kept to its budget.
    #[test]
    fn test_fixture_integrity() {
        for (fixture, rows) in [
            (transformers_reference(), ROWS.to_vec()),
            (transformers_smoke_reference(), SMOKE_ROWS.to_vec()),
            (transformers_bf16_reference(), BF16_ROWS.to_vec()),
        ] {
            let mut rows = rows;
            rows.sort_unstable();
            assert_eq!(fixture.keys().map(String::as_str).collect::<Vec<_>>(), rows);
            for (row, record) in &fixture {
                assert_eq!(record.ids.len(), record.margins.len(), "{row}");
                assert_eq!(record.prompt_ids[0], begin_of_text(row), "{row}");
                assert_eq!(
                    record.last_logits.samples.len(),
                    record.last_logits.expected_samples(),
                    "{row}"
                );
            }
        }
        for (row, record) in &transformers_bf16_reference() {
            let gap = record.f32_last_logits_max_abs.expect("bf16's own error");
            assert!(
                gap < BF16_NEAR_TIE.value.default_value() * 4.0,
                "{row}: {gap}"
            );
        }
        let vision = transformers_vision_reference();
        assert_eq!(
            vision.keys().map(String::as_str).collect::<Vec<_>>(),
            VISION_ROWS
        );
        for (row, record) in &vision {
            assert_eq!(record.prompt_ids[0], begin_of_text(row), "{row}");
            assert!(record.prompt_ids.contains(&IMAGE_TOKEN), "{row}");
            assert_eq!(
                record.pixel_values.samples.len(),
                record.pixel_values.expected_samples(),
                "{row}"
            );
            for decode in [&record.f32, &record.bf16] {
                assert_eq!(decode.ids.len(), decode.margins.len(), "{row}");
                assert_eq!(
                    decode.last_logits.samples.len(),
                    decode.last_logits.expected_samples(),
                    "{row}"
                );
            }
            let gap = record
                .bf16
                .f32_last_logits_max_abs
                .expect("bf16's own error");
            assert!(
                gap < BF16_NEAR_TIE.value.default_value() * 4.0,
                "{row}: {gap}"
            );
        }
        let chat = chat_reference();
        let mut rows = CHAT_ROWS.to_vec();
        rows.sort_unstable();
        assert_eq!(chat.keys().map(String::as_str).collect::<Vec<_>>(), rows);
        let now = now();
        let iso = format!(
            "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}",
            now.year(),
            u8::from(now.month()),
            now.day(),
            now.hour(),
            now.minute(),
            now.second()
        );
        for (row, record) in &chat {
            assert!(!record.encode.is_empty() && !record.templates.is_empty());
            assert_eq!(record.now, iso, "{row}");
            for case in &record.templates {
                // Llama Guard 3 8B's template writes a space before it.
                assert!(
                    case.ids[..2].contains(&begin_of_text(row)),
                    "{row} {}",
                    case.name
                );
            }
        }
        let mllama_chat = mllama::chat_reference();
        assert_eq!(
            mllama_chat.keys().map(String::as_str).collect::<Vec<_>>(),
            mllama::CHAT_ROWS
        );
        for (row, record) in &mllama_chat {
            assert_eq!(record.now, iso, "{row}");
            assert!(
                record
                    .templates
                    .iter()
                    .any(|case| case.messages[0].role == "system"),
                "{row}: a system turn"
            );
            for case in &record.templates {
                assert_eq!(case.ids[0], begin_of_text(row), "{row} {}", case.name);
                assert!(!case.ids.contains(&IMAGE_TOKEN), "{row} {}", case.name);
            }
        }
        for (replies, rows) in [
            (chat_replies_reference(), SESSION_ROWS.to_vec()),
            (mllama::chat_replies_reference(), mllama::CHAT_ROWS.to_vec()),
        ] {
            let mut rows = rows;
            rows.sort_unstable();
            assert_eq!(replies.keys().map(String::as_str).collect::<Vec<_>>(), rows);
            for (row, sessions) in &replies {
                assert!(!sessions.is_empty(), "{row}");
                for session in sessions {
                    for reply in &session.replies {
                        assert_eq!(reply.ids.len(), reply.margins.len(), "{row}");
                        assert!(reply.ids.len() <= session.budget, "{row}");
                        assert_eq!(reply.prompt_ids[0], begin_of_text(row), "{row}");
                    }
                }
            }
        }
    }
}
