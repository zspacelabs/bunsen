//! # `OLMoE` cross-check against `transformers`.
//!
//! Validates [`bunsen`]'s `OLMoE` (`kits::language::generation::olmo`, its
//! `olmoe` reader) against `transformers`' own `OlmoeForCausalLM`. The
//! checks are split by what a machine holds, the whole model being 13.8 GB
//! in bf16 and 27.7 GB in float32:
//!
//! - `olmoe-1b-7b-0924`, bf16 on disk: the whole model in bf16 on CUDA, a
//!   greedy decode (`tests/cuda_bf16.rs`); and in float32 its first
//!   [`SLICE_LAYERS`] layers on a card (`slice::`), against `transformers`'
//!   hidden states there;
//! - `olmoe-1b-7b-0125`, float32 on disk: the whole model in float32 on the
//!   CPU, a greedy decode (`greedy::`), with no bf16 rounding of its weights;
//! - `olmoe-1b-7b-0125-instruct`: the whole model in bf16 on CUDA;
//! - the 0924 SFT and Instruct and the 0125 DPO: their checkpoints' headers
//!   held to the model (`header::`).
//!
//! Every decode runs bunsen through its KV cache, under each
//! [`KVCacheStorage`]: a prefill, then one step per token.
//!
//! ## This crate hosts nothing
//!
//! The checkpoints come through bunsen's own pinned rows, fetched at run time
//! into the weights cache by the tests that read them (feature
//! **`checkpoints`**), which is off by default. No `OLMoE` file is committed:
//! the fixtures are ids, texts and logits
//! (`validation/tools/gen_olmoe_fixtures.py` writes them):
//!
//! - `testdata/transformers.json`: the float32 greedy decode of the 0125 base;
//! - `testdata/transformers_bf16.json`: the bf16 decodes, and how far
//!   `transformers`' own bf16 prefill logits are from its float32 ones;
//! - `testdata/transformers_slice.json`: the 0924 base's first layers' output;
//! - `testdata/tokenizer.json`: texts, and the ids each release's tokenizer
//!   encodes them to;
//! - `testdata/chat.json`: conversations, as each release's chat template
//!   renders them, and their ids.
//!
//! `cargo validate` (`validation/tools/validate`) runs this crate under a
//! profile (`validation/models.yml`). Every test of a model has the model's
//! id in its path (`slice::olmoe_1b_7b_0924`), which is how a profile's filter
//! keeps or drops it:
//!
//! ```sh
//! cd validation && cargo validate run --profile medium-core --crate olmoe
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
use validation_support::argmax;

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
    /// The rows `testdata/transformers.json` holds: the float32 decodes, on the
    /// CPU.
    pub const F32_ROWS
);

/// The `test => "row"` pairs of [`BF16_ROWS`]: `bf16_rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
#[macro_export]
macro_rules! bf16_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            olmoe_1b_7b_0924 => "olmoe-1b-7b-0924",
            olmoe_1b_7b_0125_instruct => "olmoe-1b-7b-0125-instruct",
        );
    };
}
bf16_rows!(
    /// The rows `testdata/transformers_bf16.json` holds: the bf16 decodes, on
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
    /// The rows `testdata/transformers_slice.json` holds: the float32 slices.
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
    /// The rows whose tokenizers `testdata/tokenizer.json` holds: one of each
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
    /// The rows `testdata/chat.json` holds: one of each chat template, 0924's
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

/// The top-1 minus top-2 logit under which a greedy step is a near-tie: two
/// float32 implementations may pick either token there.
pub const NEAR_TIE: f64 = 0.02;

/// The bf16 counterpart of [`NEAR_TIE`]: two bf16 implementations can each
/// be bf16's own error from float32, in opposite directions, and a near-tie
/// of the router's can flip an expert.
pub const BF16_NEAR_TIE: f64 = 0.5;

/// The most a bf16 record's own error (`f32_last_logits_max_abs`) may be,
/// for its fixture to be sane. A bf16 run of a real `OLMoE` flips experts:
/// over the fixtures' prompt, `transformers`' own bf16 run chooses other
/// experts than its float32 one for 7 token-layers of the 0924 base, its
/// prefill's logits 0.09 from float32's, and for 18 of the 0125 Instruct,
/// 2.42 from them, of logits up to about 11.5.
pub const BF16_OWN_ERROR_BOUND: f64 = 4.0;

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

/// One text and its ids.
#[derive(Debug, Deserialize)]
pub struct EncodeCase {
    /// The text.
    pub text: String,
    /// Its ids, no special tokens added.
    pub ids: Vec<i64>,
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

/// Reads `testdata/transformers_bf16.json`, by row.
pub fn transformers_bf16_reference() -> BTreeMap<String, GreedyRecord> {
    read("transformers_bf16.json")
}

/// Reads `testdata/transformers_slice.json`, by row.
pub fn transformers_slice_reference() -> BTreeMap<String, SliceRecord> {
    read("transformers_slice.json")
}

/// One conversation, as a chat template renders it.
#[derive(Debug, Deserialize)]
pub struct TemplateCase {
    /// The conversation's name.
    pub name: String,
    /// Its messages.
    pub messages: Vec<MessageRecord>,
    /// Whether the render ends with the assistant's turn opened.
    pub add_generation_prompt: bool,
    /// `transformers`' render.
    pub text: String,
    /// The ids the render encodes to, no special tokens added.
    pub ids: Vec<i64>,
}

/// One message of a conversation.
#[derive(Debug, Deserialize)]
pub struct MessageRecord {
    /// `system`, `user` or `assistant`.
    pub role: String,
    /// Its text.
    pub content: String,
}

/// One row of `testdata/chat.json`.
#[derive(Debug, Deserialize)]
pub struct ChatRecord {
    /// Its renders.
    pub templates: Vec<TemplateCase>,
}

/// Reads `testdata/chat.json`, by row.
pub fn chat_reference() -> BTreeMap<String, ChatRecord> {
    read("chat.json")
}

/// Reads `testdata/tokenizer.json`: by row, texts and their ids.
pub fn tokenizer_reference() -> BTreeMap<String, Vec<EncodeCase>> {
    read("tokenizer.json")
}

/// The tolerance of bunsen's float32 prefill logits against `transformers`'
/// float32: relative `1e-2`, absolute `5e-3`.
pub const TRANSFORMERS_LOGITS: NamedTolerance =
    NamedTolerance::new("transformers logits", 1e-2, 5e-3);

/// The tolerance of a float32 slice's output against `transformers`':
/// relative `1e-2`, absolute `1e-2`, the Qwen3.5 slice's.
pub const SLICE_HIDDEN: NamedTolerance = NamedTolerance::new("slice hidden", 1e-2, 1e-2);

pub use validation_support::weights_cache;

/// An `OLMoE` pretrained by name, in f32 at least: what the f32 suites hold
/// to `transformers` in f32.
pub fn load_construct(
    name: &str,
    device: &Device,
) -> std::sync::Arc<OlmoConstruct> {
    load_construct_with(name, device, LoadPolicy::min_precision(FloatDType::F32))
}

/// An `OLMoE` pretrained by name under `policy`.
pub fn load_construct_with(
    name: &str,
    device: &Device,
    policy: LoadPolicy,
) -> std::sync::Arc<OlmoConstruct> {
    bunsen::kits::language::generation::olmo::pretrained::default_olmoe_factory()
        .load_construct(name, &weights_cache(), device, policy)
        .unwrap_or_else(|e| panic!("load {name}: {e}"))
}

/// A bunsen cached decode: a prefill of `prompt`, then one step per token of
/// `fed`, through the model's KV cache under `storage`.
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

/// Every row's checkpoint `config.json`: one geometry. Fetches the configs
/// alone.
#[cfg(all(test, feature = "checkpoints"))]
mod configs;

/// bunsen's tokenizer against `transformers`', each release's. Fetches the
/// tokenizer files alone.
#[cfg(all(test, feature = "checkpoints"))]
mod tokenizer;

/// The rows checked from their checkpoints' headers alone.
#[cfg(all(test, feature = "checkpoints"))]
mod headers;

/// Each release's chat template, as `bunsen_tool::language::chat` renders it,
/// against `transformers`'. Fetches the tokenizer files alone.
#[cfg(all(test, feature = "checkpoints"))]
mod chat;

/// bunsen's float32 greedy decode of the 0125 base against `transformers`'.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod greedy;

/// The 0924 base's first layers in float32 against `transformers`'.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod slice;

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
            (transformers_reference(), &F32_ROWS[..]),
            (transformers_bf16_reference(), &BF16_ROWS[..]),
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
