//! Testing support for `VoxCPM`: [`VoxCpmToy`], the toy Caramel-2 that
//! `validation/tools/gen_voxcpm_toy_fixtures.py` writes in the release's
//! layouts (`toy.config.json`, `toy.model.safetensors`,
//! `toy.voices.safetensors`) with caramel.py's outputs on it
//! (`toy.io.safetensors`), read once and built into each block.

use alloc::{
    format,
    string::String,
    vec::Vec,
};
use std::path::Path;

use burn::{
    module::Module,
    store::burn_pack::Tensor as PackTensor,
    tensor::Device,
};
use serde_json::Value;

use crate::{
    blocks::transformers::embedding::RopeScaling,
    burner::module::{
        CanonicalKeys,
        ModuleInit,
        Rekey,
        module_param_shapes,
    },
    kits::{
        language::generation::attention_lm::AttentionLmContractConfig,
        speech::tts::voxcpm::{
            blocks::{
                VoxCpmBackbone,
                VoxCpmBackboneConfig,
                VoxCpmKvPrefix,
                VoxCpmLocalDit,
                VoxCpmLocalDitConfig,
                VoxCpmLocalEncoder,
                VoxCpmLocalEncoderConfig,
                VoxCpmModel,
                VoxCpmModelConfig,
            },
            interop::caramel::{
                CARAMEL_LOCAL_DIT_PREFIX,
                CARAMEL_LOCAL_ENCODER_PREFIX,
                caramel_backbone_rekey,
                caramel_local_dit_rekey,
                caramel_local_encoder_rekey,
            },
        },
    },
    support::testing::ToyFixture,
};

/// The toy Caramel-2: its config, caramel.py's answers, its weights and its
/// voices, from which each block builds.
pub struct VoxCpmToy {
    /// `toy.config.json`, in Caramel's own schema.
    pub config: Value,

    /// `toy.io.safetensors`: caramel.py's inputs and outputs.
    pub io: ToyFixture,

    /// `toy.model.safetensors`'s tensors, under the release's names.
    pub weights: Vec<PackTensor>,

    /// `toy.voices.safetensors`: each voice's prefixes and vector.
    pub voices: ToyFixture,

    /// The device the blocks build on.
    pub device: Device,
}

impl VoxCpmToy {
    /// The toy in `dir` (`testdata!("voxcpm")`), on `device`.
    ///
    /// # Panics
    /// When a file does not read.
    pub fn load(
        dir: impl AsRef<Path>,
        device: &Device,
    ) -> Self {
        let dir = dir.as_ref();
        let config = serde_json::from_slice(
            &std::fs::read(dir.join("toy.config.json")).expect("read the toy config"),
        )
        .expect("parse the toy config");
        let mut model = ToyFixture::load(dir.join("toy.model.safetensors"), device);
        Self {
            config,
            io: ToyFixture::load_io(dir.join("toy.io.safetensors"), device),
            weights: model.take_weights(),
            voices: ToyFixture::load_io(dir.join("toy.voices.safetensors"), device),
            device: device.clone(),
        }
    }

    /// A count in the config.
    fn count(value: &Value) -> usize {
        value.as_u64().expect("a count") as usize
    }

    /// The geometry of the stack of the config's `section` (`backbone`,
    /// `encoder` or `flow`), as caramel.py builds it: the section's widths,
    /// layers and heads (and vocabulary, if it has one), and the backbone's
    /// key/value heads, epsilon, base and `LongRoPE`.
    pub fn stack_lm(
        &self,
        section: &str,
    ) -> AttentionLmContractConfig {
        let (b, s) = (&self.config["backbone"], &self.config[section]);
        let n = Self::count;
        let f = |v: &Value| v.as_f64().expect("a number");
        let factors = |v: &Value| v.as_array().expect("a list").iter().map(f).collect();
        AttentionLmContractConfig::new(
            s.get("vocab_size").map_or(0, n),
            n(&s["hidden_size"]),
            n(&s["num_layers"]),
            n(&s["num_heads"]),
            n(&b["num_kv_heads"]),
            n(&s["head_dim"]),
            n(&s["intermediate_size"]),
        )
        .with_rms_eps(f(&b["rms_eps"]))
        .with_rope_theta(f(&b["rope_theta"]))
        .with_rope_scaling(RopeScaling::long_rope(
            factors(&b["rope_short_factor"]),
            factors(&b["rope_long_factor"]),
            n(&b["rope_orig_max_pos"]),
            n(&b["max_pos"]),
        ))
    }

    /// The latent width, `feat_dim`.
    pub fn feat_dim(&self) -> usize {
        Self::count(&self.config["feat_dim"])
    }

    /// The config's `max_length`: the most positions a decode's caches
    /// hold.
    pub fn max_length(&self) -> usize {
        Self::count(&self.config["max_length"])
    }

    /// The latents a patch holds, `patch_size`.
    pub fn patch_size(&self) -> usize {
        Self::count(&self.config["patch_size"])
    }

    /// The local encoder's config.
    pub fn local_encoder_config(&self) -> VoxCpmLocalEncoderConfig {
        VoxCpmLocalEncoderConfig::new(self.stack_lm("encoder"), self.feat_dim())
    }

    /// The local diffusion transformer's config.
    pub fn local_dit_config(&self) -> VoxCpmLocalDitConfig {
        VoxCpmLocalDitConfig::new(self.stack_lm("flow"), self.feat_dim())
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
        let c = &self.config;
        let b = &c["backbone"];
        VoxCpmBackboneConfig::new(
            self.stack_lm("backbone"),
            Self::count(&b["residual_layers"]),
            Self::count(&c["fsq_dim"]),
            Self::count(&c["fsq_scale"]),
            Self::count(&c["encoder"]["hidden_size"]),
            Self::count(&c["flow"]["hidden_size"]),
        )
        .with_residual_rope(!b["residual_no_rope"].as_bool().expect("a flag"))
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

    /// The whole model's config: the parts', the patch size and
    /// `max_length`.
    pub fn model_config(&self) -> VoxCpmModelConfig {
        VoxCpmModelConfig::new(
            self.backbone_config(),
            self.local_encoder_config(),
            self.local_dit_config(),
            self.patch_size(),
            self.max_length(),
        )
    }

    /// The whole model, each part loaded as [`backbone`](Self::backbone),
    /// [`local_encoder`](Self::local_encoder) and
    /// [`local_dit`](Self::local_dit) load it: every tensor of the file.
    pub fn model(&self) -> VoxCpmModel {
        self.model_config()
            .try_check()
            .expect("the toy's parts join");
        VoxCpmModel {
            backbone: self.backbone(),
            local_encoder: self.local_encoder(),
            local_dit: self.local_dit(),
            patch_size: self.patch_size(),
            max_length: self.max_length(),
        }
    }

    /// The voice `name`'s prefixes: the base language model's
    /// (`{name}.bk`, `{name}.bv`), then the residual one's (`.rk`, `.rv`).
    pub fn voice(
        &self,
        name: &str,
    ) -> [VoxCpmKvPrefix; 2] {
        let prefix = |k: &str, v: &str| VoxCpmKvPrefix {
            keys: self.voices.io(&format!("{name}.{k}")),
            values: self.voices.io(&format!("{name}.{v}")),
        };
        [prefix("bk", "bv"), prefix("rk", "rv")]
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
