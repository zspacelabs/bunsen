pub(crate) use std::collections::BTreeMap;

pub(crate) use bunsen::{
    data::formats::LoadPolicy,
    kits::language::generation::{
        driver::DynCachedLm,
        mllama::{
            MllamaConstruct,
            decode::MllamaDecodeState,
            interop::transformers::mllama_image_processor_config_from_path,
            pretrained::{
                PREPROCESSOR_CONFIG,
                default_mllama_factory,
            },
            processor::MllamaImageInputs,
        },
    },
    ops::transformers::attention::KVCacheStorage,
    support::testing::{
        NamedTolerance,
        TensorRecord,
    },
};
pub(crate) use burn::prelude::*;
pub(crate) use serde::Deserialize;
pub(crate) use validation_support::{
    chat::{
        SessionRecord,
        TemplateCase,
    },
    lm::GreedyRecord,
    load_cached_construct,
    read_testdata,
};

/// The family's fixture `name`, under its `testdata/`.
pub(crate) fn read<T: serde::de::DeserializeOwned>(name: &str) -> T {
    read_testdata(
        concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/mllama/mllama"),
        name,
    )
}

/// The `test => "row"` pairs of [`VISION_ROWS`]: `mllama_vision_rows!(check)`
/// writes a test of each row ([`validation_support::row_tests!`]).
#[macro_export]
macro_rules! mllama_vision_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            llama_3_2_11b_vision_instruct => "llama-3.2-11b-vision-instruct",
        );
    };
}
mllama_vision_rows!(
    /// The rows `testdata/mllama/mllama/transformers_vision.json` holds: Llama 3.2 Vision's.
    pub const VISION_ROWS
);

/// The `test => "row"` pairs of [`CHAT_ROWS`]: `mllama_chat_rows!(check)`
/// writes a test of each row ([`validation_support::row_tests!`]).
#[macro_export]
macro_rules! mllama_chat_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            llama_3_2_11b_vision_instruct => "llama-3.2-11b-vision-instruct",
        );
    };
}
mllama_chat_rows!(
    /// The rows `testdata/mllama/mllama/chat.json` and `chat_replies.json` hold: the chat
    /// model's.
    pub const CHAT_ROWS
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

/// One row of `testdata/mllama/mllama/chat.json`: text conversations, a
/// system turn among them, rendered by the row's chat template, its user
/// and assistant turns' content as parts and a system turn's a string.
#[derive(Debug, Deserialize)]
pub struct ChatRecord {
    /// Conversations rendered and encoded.
    pub templates: Vec<TemplateCase>,
    /// The time the templates rendered at, as Python's `isoformat` writes it
    /// ([`now`](crate::lm_decoder::llama::now)'s).
    pub now: String,
}

/// Reads `testdata/mllama/mllama/chat.json`, by row.
pub fn chat_reference() -> BTreeMap<String, ChatRecord> {
    read("chat.json")
}

/// Reads `testdata/mllama/mllama/chat_replies.json`, by row: `transformers`'
/// greedy chat replies in bf16, text only.
pub fn chat_replies_reference() -> BTreeMap<String, Vec<SessionRecord>> {
    read("chat_replies.json")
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
        "{}/testdata/mllama/mllama/{}",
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

/// The key [`vision_decode`] gives its one image.
pub const IMAGE_KEY: u64 = 0;

/// bunsen's last-position logits of `record`'s prompt, then of each of `fed`
/// in turn, through the driver's path: `bundle` as a [`DynCachedLm`] (as the
/// LM kit table serves it), its decode state given the image
/// ([`Mllama::set_images`](bunsen::kits::language::generation::mllama::blocks::Mllama::set_images),
/// through the state's [`MllamaDecodeState`]), the prompt prefilled (the
/// image's tokens projected once, into the cross-attention slots), then
/// each token stepped, its cross-attention row the prompt's last, as
/// `transformers`' `generate` steps it.
///
/// # Panics
/// When the state does not hold every token after the decode.
pub fn vision_decode(
    bundle: &MllamaConstruct,
    record: &VisionRecord,
    fed: &[i64],
    storage: KVCacheStorage,
    device: &Device,
) -> Vec<Tensor<2>> {
    let inputs = vision_inputs(bundle, record, device);
    let lm: &dyn DynCachedLm = bundle;
    let prompt = &record.prompt_ids;
    let total = prompt.len() + fed.len();
    let ids = |ids: &[i64]| {
        Tensor::<2, Int>::from_data(TensorData::new(ids.to_vec(), [1, ids.len()]), device)
    };
    let mut state = lm.decode_state(1, total, storage, device);
    bundle
        .model
        .set_images(state.state_mut(), Some((vec![IMAGE_KEY], inputs)));
    let mut out = vec![lm.prefill_ids(ids(prompt), &mut state)];
    for &id in fed {
        out.push(lm.step(ids(&[id]), &mut state));
    }
    let state: &mut MllamaDecodeState = state.state_mut();
    assert_eq!(state.pos(), total);
    assert_eq!(state.image_keys(), [IMAGE_KEY]);
    out
}

/// `name`'s Mllama construct from the weights cache, loaded under `policy`.
pub fn load_vision_construct(
    name: &str,
    device: &Device,
    policy: LoadPolicy,
) -> std::sync::Arc<MllamaConstruct> {
    load_cached_construct(&default_mllama_factory(), name, device, policy)
}
