//! Testing support for Qwen3-TTS: [`Qwen3TtsToy`], the toy checkpoint that
//! `validation/tools/gen_qwen3_tts_toy_fixtures.py` writes (`toy.config.json`
//! and `toy.safetensors`), read once and built into any of its parts.

use alloc::{
    string::String,
    vec::Vec,
};
use std::path::Path;

use burn::{
    store::burn_pack::Tensor as PackTensor,
    tensor::Device,
};

use crate::{
    blocks::transformers::decoders::depth::DepthDecoder,
    burner::module::ModuleInit,
    kits::{
        speech::tts::qwen3_tts::{
            blocks::{
                Qwen3TtsCodecDecoder,
                Qwen3TtsCodecDecoderContractConfig,
                Qwen3TtsModel,
                Qwen3TtsModelConfig,
                Qwen3TtsTalker,
            },
            interop::qwen_tts::{
                Qwen3TtsCodecDecoderMirror,
                Qwen3TtsPromptMirror,
                code_predictor_config,
                load_code_predictor_tensors,
                load_codec_decoder_tensors,
                load_model_tensors,
                load_talker_tensors,
                model_config,
                talker_config,
            },
        },
        support::transformers::interop::TransformersConfigJson,
    },
    support::testing::ToyFixture,
};

/// The toy fixture's prompt modes: each holds its prompt's embeddings, its
/// trailing text, and the take's codes and logits under `{mode}.`.
pub const QWEN3_TTS_TOY_MODES: [&str; 6] = [
    "english",
    "english_upfront",
    "auto",
    "dialect",
    "instructed",
    "described",
];

/// The Qwen3-TTS toy: its `config.json`, its fixture's answers, and its
/// weights, from which each part builds.
pub struct Qwen3TtsToy {
    /// `toy.config.json`'s text: `model` (the release's `config.json`) and
    /// `codec` (the tokenizer's).
    pub config: String,

    /// The fixture's answers; its weights are taken.
    pub fixture: ToyFixture,

    /// The checkpoint's tensors, which each part loads from.
    pub weights: Vec<PackTensor>,

    /// The device the parts build on.
    pub device: Device,
}

impl Qwen3TtsToy {
    /// The toy in `dir` (`testdata!("qwen3_tts")`), on `device`.
    ///
    /// # Panics
    /// When a file does not read.
    pub fn load(
        dir: impl AsRef<Path>,
        device: &Device,
    ) -> Self {
        let dir = dir.as_ref();
        let config =
            std::fs::read_to_string(dir.join("toy.config.json")).expect("read the toy config");
        let mut fixture = ToyFixture::load(dir.join("toy.safetensors"), device);
        let weights = fixture.take_weights();
        Self {
            config,
            fixture,
            weights,
            device: device.clone(),
        }
    }

    /// The config's `model` section, as `transformers` reads it.
    pub fn model_json(&self) -> TransformersConfigJson {
        TransformersConfigJson::parse(&self.config)
            .and_then(|c| c.section("model"))
            .expect("the toy's model config")
    }

    /// The config's `model.talker_config` section.
    pub fn talker_json(&self) -> TransformersConfigJson {
        self.model_json()
            .section("talker_config")
            .expect("the toy's talker_config")
    }

    /// The config's prompt ids (the `model` section's).
    pub fn prompt_mirror(&self) -> Qwen3TtsPromptMirror {
        serde_json::from_value(self.json()["model"].clone()).expect("the toy's ids")
    }

    /// The talker, its weights loaded.
    pub fn talker(&self) -> Qwen3TtsTalker {
        let config = talker_config(&self.talker_json()).expect("the toy's talker");
        let mut talker: Qwen3TtsTalker = config.init(&self.device);
        load_talker_tensors(&mut talker, self.weights.clone(), None).expect("the toy's talker");
        talker
    }

    /// The code predictor, its weights loaded.
    pub fn code_predictor(&self) -> DepthDecoder {
        let talker = self.talker_json();
        let width = talker_config(&talker).expect("the toy's talker").lm.d_model;
        let config = code_predictor_config(
            &talker
                .section("code_predictor_config")
                .expect("the toy's code_predictor_config"),
            width,
        )
        .expect("the toy's code predictor");
        let mut predictor: DepthDecoder = config.init(&self.device);
        load_code_predictor_tensors(&mut predictor, self.weights.clone(), None)
            .expect("the toy's code predictor");
        predictor
    }

    /// The whole model's config and the model, its weights loaded.
    pub fn model(&self) -> (Qwen3TtsModelConfig, Qwen3TtsModel) {
        let config = model_config(&self.model_json()).expect("the toy's model");
        let mut model: Qwen3TtsModel = config.init(&self.device);
        load_model_tensors(&mut model, self.weights.clone(), None).expect("the toy's model");
        (config, model)
    }

    /// The codec decoder's config and the decoder, its weights loaded.
    pub fn codec(&self) -> (Qwen3TtsCodecDecoderContractConfig, Qwen3TtsCodecDecoder) {
        let mirror: Qwen3TtsCodecDecoderMirror =
            serde_json::from_value(self.json()["codec"]["decoder_config"].clone())
                .expect("the toy's decoder_config");
        let config = mirror.codec_decoder_config().expect("the toy's codec");
        let mut codec: Qwen3TtsCodecDecoder = config.init(&self.device);
        load_codec_decoder_tensors(&mut codec, &config, self.weights.clone(), None)
            .expect("the toy's codec");
        (config, codec)
    }

    fn json(&self) -> serde_json::Value {
        serde_json::from_str(&self.config).expect("parse the toy config")
    }
}
