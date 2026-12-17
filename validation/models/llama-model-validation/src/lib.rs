//! # Llama cross-check against `transformers`.
//!
//! Validates [`bunsen`]'s Llama (`kits::language::generation::llama`) against
//! `transformers`' own greedy decodes, in float32, of `llama-3.2-1b`,
//! `llama-3.2-1b-instruct`, `llama-3.2-3b-instruct`, `llama-guard-3-1b`
//! (the untied head, and NTK-by-parts at a factor of 8 rather than 32) and
//! `llama-2-7b-chat` (multi-head, on the CPU: stored in f16, it loads in f32,
//! 27 GB); of `llama-2-13b-chat`, past a device in f32, by a `load` and a
//! short `smoke` decode on the CPU (`large::`); and
//! in bf16, on `--features cuda` (which runs bunsen in bf16 too: in float32
//! an 8B does not fit a 24 GB device), of `llama-3-8b-instruct`,
//! `llama-3.1-8b-instruct` and `llama-guard-3-8b`. Llama 3.2 Vision
//! (`kits::language::generation::mllama`), `llama-3.2-11b-vision-instruct`,
//! is checked the same way in bf16 on cuda (`vision_bf16::`), and in float32
//! on the CPU by a check run by name (`vision::`, 43 GB); both feed the model
//! `transformers`' own pixels (its resized image, which bunsen's processor
//! turns into them exactly) and hold bunsen's processing of the original
//! image to `transformers`' within the resampling's rounding, since 40 vision
//! layers carry a pixel's rounding into the logits. Every comparison runs
//! bunsen through its
//! [`KVCache`](bunsen::ops::transformers::attention::KVCache), under each
//! [`KVCacheStorage`]. The chat rows also hold `bunsen_tool::language::chat`'s
//! tokenizer and chat template to `transformers`' (Llama 3.2's template
//! dating its system turn by `strftime_now`; Llama Guard 3 1B's reading
//! content parts and listing its categories in order; Llama 3's, 3.1's and
//! Guard 3 8B's; Llama 2's `[INST]`), and the 1B rows' sessions to
//! `transformers`' greedy replies, turn by turn.
//!
//! ## This crate hosts nothing
//!
//! The checkpoints come through bunsen's own pinned rows, from Meta's gated
//! `meta-llama/` repos, fetched at run time into the weights cache by the
//! tests that read them (feature **`checkpoints`**), which is off by default;
//! the Hub token's account must have accepted each family's license. No Llama
//! file is committed here: the fixtures are ids, texts and logits
//! (`validation/tools/gen_llama_fixtures.py` writes them):
//!
//! - `testdata/transformers.json`: the float32 greedy decodes, of [`ROWS`];
//! - `testdata/transformers_smoke.json`: the short float32 decodes of
//!   [`SMOKE_ROWS`];
//! - `testdata/transformers_bf16.json`: the bf16 greedy decodes of
//!   [`BF16_ROWS`], and how far `transformers`' own bf16 prefill logits are
//!   from its float32 ones;
//! - `testdata/transformers_vision.json`
//!   (`validation/tools/gen_mllama_fixtures.py`): the float32 and bf16 greedy
//!   decodes of [`VISION_ROWS`] from an image and a question, and the
//!   processor's pixels; with the resized image beside it,
//!   `testdata/banana.ROW.png`;
//! - `testdata/chat.json`: the tokenizer and chat template of [`CHAT_ROWS`] on
//!   fixed texts and conversations, rendered at [`now`];
//! - `testdata/chat_replies.json`: the greedy replies of [`SESSION_ROWS`] in
//!   sessions.
//!
//! `cargo validate` (`validation/tools/validate`) runs this crate under a
//! profile (`validation/models.yml`). Every test of a model has the model's
//! id in its path (`greedy::llama_3_2_1b`), which is how a profile's filter
//! keeps or drops it:
//!
//! ```sh
//! cd validation && cargo validate run --profile medium-core --crate llama
//! ```

#![cfg_attr(not(feature = "checkpoints"), allow(unused))]

use std::collections::BTreeMap;

use bunsen::{
    blocks::transformers::{
        attention::cross_attention::CrossSides,
        models::language_decoder::LmKvForwardHidden,
    },
    burner::module::ModuleInit,
    data::formats::LoadPolicy,
    kits::language::generation::{
        llama::LlamaConstruct,
        mllama::{
            MllamaConstruct,
            blocks::MllamaVisionMeta,
            interop::transformers::mllama_image_processor_config_from_path,
            pretrained::PREPROCESSOR_CONFIG,
            processor::{
                MllamaImageInputs,
                mllama_cross_attention_mask,
            },
        },
    },
    ops::transformers::attention::{
        KVCacheModel,
        KVCacheStorage,
    },
    support::testing::{
        NamedTolerance,
        TensorRecord,
        TestBackend,
    },
};
use burn::{
    prelude::*,
    tensor::FloatDType,
};
use serde::Deserialize;
use time::OffsetDateTime;
use validation_support::argmax;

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
    /// The rows `testdata/transformers.json` holds.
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
    /// The rows `testdata/transformers_smoke.json` holds: those too large for a
    /// device in float32 and for bf16 (stored in f16, which bunsen widens), each
    /// checked on the CPU by a `load` and a `smoke` check (`large::`).
    pub const SMOKE_ROWS
);

/// The `test => "row"` pairs of [`BF16_ROWS`]: `bf16_rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
#[macro_export]
macro_rules! bf16_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            llama_3_8b_instruct => "llama-3-8b-instruct",
            llama_3_1_8b_instruct => "llama-3.1-8b-instruct",
            llama_guard_3_8b => "llama-guard-3-8b",
        );
    };
}
bf16_rows!(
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
    /// The rows `testdata/chat.json` holds: every chat template.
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
    /// The rows `testdata/chat_replies.json` holds: the chat rows a 24 GB device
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
fn is_llama_2(row: &str) -> bool {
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

/// The top-1 minus top-2 logit under which a greedy step is a near-tie: two
/// float32 implementations may pick either token there.
pub const NEAR_TIE: f64 = 0.02;

/// The bf16 counterpart of [`NEAR_TIE`]: two bf16 implementations can each
/// be bf16's own error from float32, in opposite directions.
pub const BF16_NEAR_TIE: f64 = 0.5;

/// One greedy decode, through `transformers`' own KV cache.
#[derive(Debug, Deserialize)]
pub struct GreedyRecord {
    /// The prompt's ids, `<|begin_of_text|>` first; a Vision decode's are its
    /// [`VisionRecord`]'s.
    #[serde(default)]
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

/// Reads `testdata/transformers_smoke.json`, by row.
pub fn transformers_smoke_reference() -> BTreeMap<String, GreedyRecord> {
    read("transformers_smoke.json")
}

/// Reads `testdata/transformers_bf16.json`, by row.
pub fn transformers_bf16_reference() -> BTreeMap<String, GreedyRecord> {
    read("transformers_bf16.json")
}

/// One row of `testdata/chat.json`.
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

/// One text and its ids.
#[derive(Debug, Deserialize)]
pub struct EncodeCase {
    /// The text.
    pub text: String,
    /// Its ids, no special tokens added.
    pub ids: Vec<i64>,
    /// The text `transformers` decodes the ids to: not always the text
    /// (Llama 2's decoder strips one leading space).
    pub decoded: String,
}

/// One conversation, rendered.
#[derive(Debug, Deserialize)]
pub struct TemplateCase {
    /// The conversation's name.
    pub name: String,
    /// The conversation.
    pub messages: Vec<MessageCase>,
    /// Whether the assistant's next turn is opened.
    pub add_generation_prompt: bool,
    /// What `apply_chat_template` rendered.
    pub text: String,
    /// The text's ids.
    pub ids: Vec<i64>,
}

/// One turn of a [`TemplateCase`].
#[derive(Debug, Deserialize)]
pub struct MessageCase {
    /// The role.
    pub role: String,
    /// The content.
    pub content: String,
}

/// Reads `testdata/chat.json`, by row.
pub fn chat_reference() -> BTreeMap<String, ChatRecord> {
    read("chat.json")
}

/// One session of `testdata/chat_replies.json`.
#[derive(Debug, Deserialize)]
pub struct SessionRecord {
    /// The session's name.
    pub name: String,
    /// The most tokens a reply generates.
    pub budget: usize,
    /// Each turn and `transformers`' reply.
    pub replies: Vec<ReplyRecord>,
}

/// One turn of a [`SessionRecord`].
#[derive(Debug, Deserialize)]
pub struct ReplyRecord {
    /// The user's message.
    pub user: String,
    /// The rendered conversation's ids.
    pub prompt_ids: Vec<i64>,
    /// The reply's ids, its stop token included.
    pub ids: Vec<i64>,
    /// The reply's text, without it.
    pub text: String,
    /// Each step's top-1 minus top-2 logit.
    pub margins: Vec<f64>,
}

/// Reads `testdata/chat_replies.json`, by row.
pub fn chat_replies_reference() -> BTreeMap<String, Vec<SessionRecord>> {
    read("chat_replies.json")
}

/// The tolerance of a prefill's logits against `transformers`' float32:
/// relative `1e-2`, absolute `5e-3`.
///
/// On CUDA, whose TF32 matmuls round differently: relative `1e-2` and absolute
/// `5e-2`.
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
) -> std::sync::Arc<LlamaConstruct> {
    load_construct_with(name, device, LoadPolicy::min_precision(FloatDType::F32))
}

/// A Llama pretrained by name under `policy`.
pub fn load_construct_with(
    name: &str,
    device: &Device,
    policy: LoadPolicy,
) -> std::sync::Arc<LlamaConstruct> {
    bunsen::kits::language::generation::llama::pretrained::default_llama_factory()
        .load_construct(name, &weights_cache(), device, policy)
        .unwrap_or_else(|e| panic!("load {name}: {e}"))
}

/// A bunsen cached decode: a prefill of `prompt`, then one step per token
/// of `fed`, through the model's cache under `storage`, starting at
/// [`CACHE_CHUNK`] positions and growing by as many.
///
/// # Returns
/// The `[1, vocab]` logits after the prefill and after each step, one more
/// row than `fed` has tokens.
pub fn bunsen_decode(
    bundle: &LlamaConstruct,
    prompt: &[i64],
    fed: &[i64],
    storage: KVCacheStorage,
    device: &Device,
) -> Vec<Tensor<2>> {
    let model = &bundle.model;
    let total = prompt.len() + fed.len();
    let r_emb = model.rotary(total, device);
    let mut cache = model
        .kv_cache_config()
        .with_seq_len(CACHE_CHUNK)
        .with_chunk_size(CACHE_CHUNK)
        .with_storage(storage)
        .init(device);
    let last = |ids: &[i64], cache: &mut _| {
        let tokens =
            Tensor::<2, Int>::from_data(TensorData::new(ids.to_vec(), [1, ids.len()]), device);
        let hidden = model.forward_hidden(model.embed(tokens), &r_emb, Some(cache));
        let n = hidden.dims()[1];
        model
            .logits(hidden.slice_dim(1, n - 1..n))
            .squeeze_dim::<2>(1)
    };
    let mut out = vec![last(prompt, &mut cache)];
    for &id in fed {
        out.push(last(&[id], &mut cache));
    }
    assert_eq!(cache.pos(), total);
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

/// The `test => "row"` pairs of [`VISION_ROWS`]: `vision_rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
#[macro_export]
macro_rules! vision_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            llama_3_2_11b_vision_instruct => "llama-3.2-11b-vision-instruct",
        );
    };
}
vision_rows!(
    /// The rows `testdata/transformers_vision.json` holds: Llama 3.2 Vision's.
    pub const VISION_ROWS
);

/// Llama 3.2 Vision's image token.
pub const IMAGE_TOKEN: i64 = 128_256;

/// One Llama 3.2 Vision row's fixture: a user turn of one image and a
/// question, rendered and processed by `transformers`, and its greedy decodes
/// in float32 and bf16.
#[derive(Debug, Deserialize)]
pub struct VisionRecord {
    /// The image's file, under `bunsen-test-images`.
    pub image: String,
    /// The image as `transformers`' processor resizes it, before its padding
    /// and normalization: a PNG, under `testdata/`.
    pub resized_image: String,
    /// The question asked of it.
    pub question: String,
    /// The rendered prompt.
    pub prompt: String,
    /// Its ids.
    pub prompt_ids: Vec<i64>,
    /// `[1, 1]`: the image's tile arrangement's id.
    pub aspect_ratio_ids: Vec<Vec<i64>>,
    /// `[1, 1, max_tiles]`: its tiles.
    pub aspect_ratio_mask: Vec<Vec<Vec<i64>>>,
    /// The processor's `pixel_values`.
    pub pixel_values: TensorRecord,
    /// The float32 decode.
    pub f32: GreedyRecord,
    /// The bf16 decode, and how far its prefill logits are from float32's.
    pub bf16: GreedyRecord,
}

/// `testdata/transformers_vision.json`.
pub fn transformers_vision_reference() -> BTreeMap<String, VisionRecord> {
    read("transformers_vision.json")
}

/// bunsen's processor against `transformers`': the pixels within the
/// resampling's rounding. Each sample within 2 levels of 255, over CLIP's
/// narrowest standard deviation (0.261): 0.031. The sums within 0.4% of the
/// pixels' magnitude: a mean error of 0.3 levels (the processor fixtures'
/// bound, `mllama::processor`'s tests), over a mean magnitude of 1.09 (the
/// banana's tile). Measured: 0.13%.
pub const PIXELS: NamedTolerance = NamedTolerance::new("pixels", 4e-3, 0.031);

/// bunsen's processing of `record`'s resized image against `transformers`'
/// of its image: the same pixels but a float32 rounding (the canvas is the
/// image's size, so nothing is resampled).
pub const UNRESIZED_PIXELS: NamedTolerance = NamedTolerance::new("unresized pixels", 1e-6, 1e-6);

/// bunsen's processing of `record`'s image and of its resized image, each
/// held to `transformers`' processing of the image: the arrangement and tiles
/// exactly, the pixels within [`PIXELS`] and [`UNRESIZED_PIXELS`]. Returns
/// the resized image's, `transformers`' pixels, for a check of the model
/// alone.
pub fn vision_inputs(
    bundle: &MllamaConstruct,
    record: &VisionRecord,
    device: &Device,
) -> MllamaImageInputs {
    let path = &bundle.files[PREPROCESSOR_CONFIG];
    let processor = mllama_image_processor_config_from_path(path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let file = bunsen_test_images::ALL
        .iter()
        .find(|i| i.file == record.image)
        .unwrap_or_else(|| panic!("no test image {}", record.image));
    let resized = format!(
        "{}/testdata/{}",
        env!("CARGO_MANIFEST_DIR"),
        record.resized_image
    );
    let ints = |t: Tensor<2, Int>| t.into_data().iter::<i64>().collect::<Vec<_>>();
    let mut inputs = None;
    for (name, path, tolerance) in [
        (&record.image, file.path(), PIXELS),
        (&record.resized_image, resized.into(), UNRESIZED_PIXELS),
    ] {
        let image = bunsen::support::images::try_open_image(&path)
            .unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
        let processed = processor.process(&[vec![image]], device);
        assert_eq!(
            ints(processed.aspect_ratio_ids.clone()),
            record.aspect_ratio_ids.concat(),
            "{name}"
        );
        assert_eq!(
            processed
                .aspect_ratio_mask
                .clone()
                .into_data()
                .iter::<i64>()
                .collect::<Vec<_>>(),
            record.aspect_ratio_mask.concat().concat(),
            "{name}"
        );
        let error = record.pixel_values.assert_matches(
            &format!("{name} pixels"),
            processed.pixel_values.clone(),
            tolerance,
        );
        eprintln!("{name}: pixels within {error}");
        inputs = Some(processed);
    }
    inputs.expect("the resized image's")
}

/// bunsen's last-position logits of `record`'s prompt (its image's tokens
/// projected once, at the prefill, and read from the cross-attention slots
/// after), then of each of `fed` in turn, through the KV cache: each new
/// token's cross-attention row the prompt's last, as `transformers`'
/// `generate` steps it.
pub fn vision_decode(
    bundle: &MllamaConstruct,
    record: &VisionRecord,
    fed: &[i64],
    storage: KVCacheStorage,
    device: &Device,
) -> Vec<Tensor<2>> {
    let model = &bundle.model;
    let inputs = vision_inputs(bundle, record, device);
    let dtype = model.language_model.float_dtype();
    let states = model.image_states(
        inputs.pixel_values.cast(dtype),
        inputs.aspect_ratio_ids,
        inputs.aspect_ratio_mask,
    );
    let prompt = &record.prompt_ids;
    let mask = mllama_cross_attention_mask(
        &[prompt.as_slice()],
        IMAGE_TOKEN,
        &inputs.num_tiles,
        model.vision_model.max_tiles(),
        device,
    );
    let visible = model.cross_visible(mask);
    let n = prompt.len();
    let last_row = visible.clone().slice_dim(1, n - 1..n);
    let total = n + fed.len();
    let r_emb = model.language_model.rotary(total, device);
    let mut cache = model
        .language_model
        .kv_cache_config()
        .with_seq_len(CACHE_CHUNK)
        .with_chunk_size(CACHE_CHUNK)
        .with_storage(storage)
        .init(device);
    let mut last = |ids: &[i64], cross: CrossSides| {
        let tokens =
            Tensor::<2, Int>::from_data(TensorData::new(ids.to_vec(), [1, ids.len()]), device);
        let hidden = model.forward_hidden(tokens, &r_emb, Some(&mut cache), cross);
        let n = hidden.dims()[1];
        model
            .logits(hidden.slice_dim(1, n - 1..n))
            .squeeze_dim::<2>(1)
    };
    let mut out = vec![last(
        prompt,
        CrossSides {
            states: Some(states),
            visible: Some(visible),
        },
    )];
    for &id in fed {
        out.push(last(
            &[id],
            CrossSides {
                states: None,
                visible: Some(last_row.clone()),
            },
        ));
    }
    assert_eq!(cache.pos(), total);
    out
}

/// `name`'s Mllama construct from the weights cache, loaded under `policy`.
pub fn load_vision_construct(
    name: &str,
    device: &Device,
    policy: LoadPolicy,
) -> std::sync::Arc<MllamaConstruct> {
    bunsen::kits::language::generation::mllama::pretrained::default_mllama_factory()
        .load_construct(name, &weights_cache(), device, policy)
        .unwrap_or_else(|e| panic!("load {name}: {e}"))
}

/// `bunsen_tool::language::chat`'s tokenizer and chat template against
/// `transformers`'. Fetches each row's tokenizer files alone.
#[cfg(all(test, feature = "checkpoints"))]
mod chat;

/// bunsen's float32 greedy decodes against `transformers`', for every row.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod greedy;

/// The rows too large for a device in float32, on the CPU: a `load` and a
/// `smoke` check.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod large;

/// `bunsen_tool::language::chat`'s sessions against `transformers`' greedy
/// replies.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod chat_session;

#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod vision;

#[cfg(test)]
mod tests {
    use super::*;

    /// The fixtures are self-consistent: every record's samples cover its
    /// shape, every decode ran its whole budget from its first id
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
            assert!(gap < BF16_NEAR_TIE * 4.0, "{row}: {gap}");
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
            assert!(gap < BF16_NEAR_TIE * 4.0, "{row}: {gap}");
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
        let replies = chat_replies_reference();
        let mut rows = SESSION_ROWS.to_vec();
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
