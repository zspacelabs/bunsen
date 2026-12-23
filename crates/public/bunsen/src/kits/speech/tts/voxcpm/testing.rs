//! Testing support for `VoxCPM`: [`VoxCpmToy`], the toy Caramel-2 that
//! `validation/tools/gen_voxcpm_toy_fixtures.py` writes in the release's
//! layouts (`toy.config.json`, `toy.model.safetensors`,
//! `toy.vocoder.safetensors`, `toy.voices.safetensors`) with caramel.py's
//! outputs on it (`toy.io.safetensors`), read once and built into each block
//! through [`interop::caramel`](super::interop::caramel).

use alloc::{
    collections::BTreeMap,
    string::String,
    vec::Vec,
};
use std::path::Path;

use burn::{
    module::Module,
    store::burn_pack::Tensor as PackTensor,
    tensor::Device,
};

use crate::{
    blocks::signals::DacDecoder,
    burner::module::{
        CanonicalKeys,
        ModuleInit,
        Rekey,
        module_param_shapes,
    },
    kits::speech::tts::voxcpm::{
        VoxCpmVoice,
        blocks::{
            VoxCpmBackbone,
            VoxCpmBackboneConfig,
            VoxCpmLocalDit,
            VoxCpmLocalDitConfig,
            VoxCpmLocalEncoder,
            VoxCpmLocalEncoderConfig,
            VoxCpmModel,
            VoxCpmModelConfig,
            VoxCpmVocoderConfig,
        },
        interop::caramel::{
            CARAMEL_LOCAL_DIT_PREFIX,
            CARAMEL_LOCAL_ENCODER_PREFIX,
            CaramelConfigMirror,
            caramel_backbone_rekey,
            caramel_local_dit_rekey,
            caramel_local_encoder_rekey,
            caramel_vocoder_config,
            load_caramel_model_tensors,
            load_caramel_vocoder_tensors,
            read_caramel_voices,
        },
    },
    support::testing::ToyFixture,
};

/// The toy Caramel-2: its config, caramel.py's answers, its weights and its
/// voices, from which each block builds.
pub struct VoxCpmToy {
    /// `toy.config.json`, in Caramel's own schema.
    pub config: CaramelConfigMirror,

    /// `toy.io.safetensors`: caramel.py's inputs and outputs.
    pub io: ToyFixture,

    /// `toy.model.safetensors`'s tensors, under the release's names.
    pub weights: Vec<PackTensor>,

    /// `toy.vocoder.safetensors`'s tensors, under the release's names and
    /// MLX layouts.
    pub vocoder_weights: Vec<PackTensor>,

    /// `toy.voices.safetensors`, each voice read
    /// ([`read_caramel_voices`]).
    pub voices: BTreeMap<String, VoxCpmVoice>,

    /// The device the blocks build on.
    pub device: Device,
}

impl VoxCpmToy {
    /// The toy in `dir` (`testdata!("voxcpm")`), on `device`.
    ///
    /// # Panics
    /// When a file does not read, the config does not lower, or a voice does
    /// not read.
    pub fn load(
        dir: impl AsRef<Path>,
        device: &Device,
    ) -> Self {
        let dir = dir.as_ref();
        let weights = |name: &str| ToyFixture::load(dir.join(name), device).take_weights();
        let config = CaramelConfigMirror::from_path(&dir.join("toy.config.json"))
            .expect("read the toy config");
        let model_config = config.model_config().expect("the toy's parts join");
        let voices = read_caramel_voices(weights("toy.voices.safetensors"), &model_config, device)
            .expect("read the toy voices");
        Self {
            config,
            io: ToyFixture::load_io(dir.join("toy.io.safetensors"), device),
            weights: weights("toy.model.safetensors"),
            vocoder_weights: weights("toy.vocoder.safetensors"),
            voices,
            device: device.clone(),
        }
    }

    /// The config's `max_length`: the most positions a decode's caches
    /// hold.
    pub fn max_length(&self) -> usize {
        self.config.max_length
    }

    /// The local encoder's config.
    pub fn local_encoder_config(&self) -> VoxCpmLocalEncoderConfig {
        self.config.local_encoder_config()
    }

    /// The local diffusion transformer's config.
    pub fn local_dit_config(&self) -> VoxCpmLocalDitConfig {
        self.config.local_dit_config()
    }

    /// The local encoder, its weights loaded.
    pub fn local_encoder(&self) -> VoxCpmLocalEncoder {
        let config = self.local_encoder_config();
        let mut model = config.init(&self.device);
        let rekey = Rekey::drop_rest().mount(
            CARAMEL_LOCAL_ENCODER_PREFIX,
            "",
            caramel_local_encoder_rekey(&config),
        );
        self.load_part(&mut model, rekey, |name| {
            name.starts_with(CARAMEL_LOCAL_ENCODER_PREFIX)
        });
        model
    }

    /// The local diffusion transformer, its weights loaded.
    pub fn local_dit(&self) -> VoxCpmLocalDit {
        let mut model = self.local_dit_config().init(&self.device);
        let rekey =
            Rekey::drop_rest().mount(CARAMEL_LOCAL_DIT_PREFIX, "", caramel_local_dit_rekey());
        self.load_part(&mut model, rekey, |name| {
            name.starts_with(CARAMEL_LOCAL_DIT_PREFIX)
        });
        model
    }

    /// The language models' config: the backbone's geometry, its residual
    /// layers and rotary, the quantization, and the local stacks' widths.
    pub fn backbone_config(&self) -> VoxCpmBackboneConfig {
        self.config.backbone_config()
    }

    /// The language models, their weights loaded: every tensor outside the
    /// local stacks'.
    pub fn backbone(&self) -> VoxCpmBackbone {
        let mut model = self.backbone_config().init(&self.device);
        self.load_part(&mut model, caramel_backbone_rekey(), |name| {
            !name.starts_with(CARAMEL_LOCAL_ENCODER_PREFIX)
                && !name.starts_with(CARAMEL_LOCAL_DIT_PREFIX)
        });
        model
    }

    /// The whole model's config ([`CaramelConfigMirror::model_config`]).
    pub fn model_config(&self) -> VoxCpmModelConfig {
        self.config.model_config().expect("the toy's parts join")
    }

    /// The whole model, the whole model file loaded
    /// ([`load_caramel_model_tensors`]).
    ///
    /// # Panics
    /// When the load fails, or leaves a tensor unused.
    pub fn model(&self) -> VoxCpmModel {
        let mut model = self.model_config().init(&self.device);
        load_caramel_model_tensors(&mut model, self.weights.clone(), None)
            .expect("load the toy model");
        model
    }

    /// The vocoder's config, at the width the vocoder file gives
    /// ([`caramel_vocoder_config`]).
    pub fn vocoder_config(&self) -> VoxCpmVocoderConfig {
        caramel_vocoder_config(&self.config, &self.vocoder_weights)
            .expect("the toy vocoder's width")
    }

    /// The vocoder, the whole vocoder file loaded
    /// ([`load_caramel_vocoder_tensors`]).
    ///
    /// # Panics
    /// When the load fails, or leaves a tensor unused.
    pub fn vocoder(&self) -> DacDecoder {
        let mut decoder = self.vocoder_config().init(&self.device);
        load_caramel_vocoder_tensors(&mut decoder, self.vocoder_weights.clone(), None)
            .expect("load the toy vocoder");
        decoder
    }

    /// The voice `name`.
    ///
    /// # Panics
    /// When the toy has no such voice.
    pub fn voice(
        &self,
        name: &str,
    ) -> VoxCpmVoice {
        self.voices
            .get(name)
            .unwrap_or_else(|| panic!("the toy has no voice {name:?}"))
            .clone()
    }

    /// Loads the model file's tensors that `owns` picks into `model` by
    /// `rekey` (from the file's names), then the model's canonical names;
    /// every one of them loads, and every parameter is loaded.
    ///
    /// # Panics
    /// When the load fails, or leaves a tensor unused or a parameter
    /// unloaded.
    fn load_part<M: Module + CanonicalKeys>(
        &self,
        model: &mut M,
        rekey: Rekey,
        owns: impl Fn(&str) -> bool,
    ) {
        let tensors: Vec<_> = self
            .weights
            .iter()
            .filter(|t| owns(&t.name))
            .cloned()
            .collect();
        let count = tensors.len();
        let applied = rekey
            .then(model.canonical_rekey())
            .load(model, tensors, None)
            .expect("load the toy");
        assert!(applied.unused.is_empty(), "unused: {:?}", applied.unused);
        let mut loaded = applied.applied;
        loaded.sort();
        let mut params: Vec<String> = module_param_shapes(model)
            .into_iter()
            .map(|p| p.path)
            .collect();
        params.sort();
        assert_eq!(loaded, params);
        assert_eq!(loaded.len(), count);
    }
}
