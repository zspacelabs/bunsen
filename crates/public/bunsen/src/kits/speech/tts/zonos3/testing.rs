//! Testing support for ZONOS3: [`Zonos3Toy`], the toy checkpoint that
//! `validation/tools/gen_zonos3_toy_fixtures.py` writes (`toy.config.json` and
//! `toy.safetensors`: the language model and the codec), read once and built
//! into either part; and [`Zonos3SpeakerToy`], the toy speaker encoder
//! (`speaker_toy.*`).

use alloc::vec::Vec;
use std::path::Path;

use burn::{
    store::burn_pack::Tensor as PackTensor,
    tensor::{
        Device,
        FloatDType,
    },
};

use crate::{
    burner::module::ModuleInit,
    kits::speech::tts::zonos3::{
        blocks::{
            Zonos3Codec,
            Zonos3CodecConfig,
            Zonos3Lm,
            Zonos3LmConfig,
            Zonos3SpeakerEncoder,
            Zonos3SpeakerEncoderConfig,
        },
        interop::zonos::{
            Zonos3CodecMirror,
            Zonos3LmMirror,
            Zonos3SpeakerEncoderMirror,
            load_zonos3_codec_tensors,
            load_zonos3_lm_tensors,
            load_zonos3_speaker_tensors,
        },
    },
    support::testing::ToyFixture,
};

/// The ZONOS3 toy: its config, its fixture's answers, and its weights, from
/// which the language model and the codec build.
pub struct Zonos3Toy {
    /// `toy.config.json`: the `lm` and `codec` sections.
    pub config: serde_json::Value,

    /// The fixture's answers; its weights are taken.
    pub fixture: ToyFixture,

    /// The checkpoint's tensors, which each part loads from.
    pub weights: Vec<PackTensor>,

    /// The device the parts build on.
    pub device: Device,
}

impl Zonos3Toy {
    /// The toy in `dir` (`testdata!("zonos3")`), on `device`.
    ///
    /// # Panics
    /// When a file does not read.
    pub fn load(
        dir: impl AsRef<Path>,
        device: &Device,
    ) -> Self {
        let dir = dir.as_ref();
        let config = serde_json::from_str(
            &std::fs::read_to_string(dir.join("toy.config.json")).expect("read the toy config"),
        )
        .expect("parse the toy config");
        let mut fixture = ToyFixture::load(dir.join("toy.safetensors"), device);
        let weights = fixture.take_weights();
        Self {
            config,
            fixture,
            weights,
            device: device.clone(),
        }
    }

    /// The config's `lm` section.
    pub fn lm_mirror(&self) -> Zonos3LmMirror {
        serde_json::from_value(self.config["lm"].clone()).expect("the toy's lm section")
    }

    /// The language model's config and the model, its tensors loaded in
    /// `dtype` (`None`: as built).
    pub fn lm(
        &self,
        dtype: Option<FloatDType>,
    ) -> (Zonos3LmConfig, Zonos3Lm) {
        let config = self.lm_mirror().lm_config().expect("the toy's lm");
        let mut lm: Zonos3Lm = config.init(&self.device);
        load_zonos3_lm_tensors(&mut lm, &config, self.weights.clone(), dtype)
            .expect("the toy's lm");
        (config, lm)
    }

    /// The codec's config and the codec, its weights loaded.
    pub fn codec(&self) -> (Zonos3CodecConfig, Zonos3Codec) {
        let mirror: Zonos3CodecMirror =
            serde_json::from_value(self.config["codec"].clone()).expect("the toy's codec section");
        let config = mirror.codec_config().expect("the toy's codec");
        let mut codec: Zonos3Codec = config.init(&self.device);
        load_zonos3_codec_tensors(&mut codec, &config, self.weights.clone(), None)
            .expect("the toy's codec");
        (config, codec)
    }
}

/// The ZONOS3 toy speaker encoder: its mirror, config and model, and its
/// fixture's answers.
pub struct Zonos3SpeakerToy {
    /// `speaker_toy.config.json`'s `speaker_encoder` section.
    pub mirror: Zonos3SpeakerEncoderMirror,

    /// The encoder's config.
    pub config: Zonos3SpeakerEncoderConfig,

    /// The encoder, its weights loaded.
    pub encoder: Zonos3SpeakerEncoder,

    /// The fixture's answers; its weights are taken.
    pub fixture: ToyFixture,
}

impl Zonos3SpeakerToy {
    /// The toy speaker encoder in `dir` (`testdata!("zonos3")`), on `device`.
    ///
    /// # Panics
    /// When a file does not read or the weights do not load.
    pub fn load(
        dir: impl AsRef<Path>,
        device: &Device,
    ) -> Self {
        let dir = dir.as_ref();
        let json: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("speaker_toy.config.json"))
                .expect("read the toy config"),
        )
        .expect("parse the toy config");
        let mirror: Zonos3SpeakerEncoderMirror =
            serde_json::from_value(json["speaker_encoder"].clone())
                .expect("the toy's speaker section");
        let config = mirror.speaker_config().expect("the toy's speaker encoder");
        let mut fixture = ToyFixture::load(dir.join("speaker_toy.safetensors"), device);
        let mut encoder: Zonos3SpeakerEncoder = config.init(device);
        load_zonos3_speaker_tensors(&mut encoder, &config, fixture.take_weights(), None)
            .expect("the toy's speaker encoder");
        Self {
            mirror,
            config,
            encoder,
            fixture,
        }
    }
}
