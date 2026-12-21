pub(crate) use std::collections::BTreeMap;

pub(crate) use bunsen::{
    blocks::transformers::{
        attention::cross_attention::CrossSides,
        models::language_decoder::LmDecoderOps,
    },
    burner::module::ModuleInit,
    data::formats::LoadPolicy,
    kits::language::generation::mllama::{
        MllamaConstruct,
        blocks::MllamaVisionMeta,
        interop::transformers::mllama_image_processor_config_from_path,
        pretrained::{
            PREPROCESSOR_CONFIG,
            default_mllama_factory,
        },
        processor::{
            MllamaImageInputs,
            mllama_cross_attention_mask,
        },
    },
    ops::transformers::attention::{
        KVCacheModel,
        KVCacheStorage,
    },
    support::testing::{
        NamedTolerance,
        TensorRecord,
    },
};
pub(crate) use burn::prelude::*;
pub(crate) use serde::Deserialize;
pub(crate) use validation_support::{
    lm::GreedyRecord,
    load_cached_construct,
    read_testdata,
};

pub(crate) use crate::lm_decoder::llama::CACHE_CHUNK;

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
    load_cached_construct(&default_mllama_factory(), name, device, policy)
}
