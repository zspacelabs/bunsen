//! Caramel-2's `config.json`, in its own schema.

use alloc::{
    string::String,
    vec::Vec,
};
use std::path::Path;

use serde::Deserialize;

use crate::{
    blocks::transformers::embedding::RopeScaling,
    errors::{
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
        sys_at,
    },
    kits::{
        language::generation::attention_lm::AttentionLmContractConfig,
        speech::tts::voxcpm::blocks::{
            VoxCpmBackboneConfig,
            VoxCpmLocalDitConfig,
            VoxCpmLocalEncoderConfig,
            VoxCpmModelConfig,
            VoxCpmVocoderConfig,
        },
    },
};

/// Caramel-2's `config.json`, under its own names: Caramel's schema, which
/// caramel.py reads (not `VoxCPM`'s). Fields caramel.py does not read are
/// not kept.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct CaramelConfigMirror {
    /// The model's name (`caramel-2`).
    pub model: String,

    /// The output's sample rate, in Hz.
    pub sample_rate: u32,

    /// The latents a patch holds.
    pub patch_size: usize,

    /// The latent width.
    pub feat_dim: usize,

    /// The most positions a decode's caches hold.
    pub max_length: usize,

    /// The quantization's latent width.
    pub fsq_dim: usize,

    /// The quantization's levels each side of zero.
    pub fsq_scale: usize,

    /// The language models' section.
    pub backbone: CaramelBackboneMirror,

    /// The local encoder's section.
    pub encoder: CaramelLocalStackMirror,

    /// The local diffusion transformer's section.
    pub flow: CaramelLocalStackMirror,

    /// The vocoder's blocks' upsampling rates, in order.
    pub vocoder_rates: Vec<usize>,
}

/// The `backbone` section of Caramel-2's `config.json`: the base language
/// model's geometry, shared by the residual one, and the rotary embedding
/// every stack turns by.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct CaramelBackboneMirror {
    /// The text vocabulary.
    pub vocab_size: usize,

    /// The width.
    pub hidden_size: usize,

    /// The feed-forward's hidden width.
    pub intermediate_size: usize,

    /// The base language model's layers.
    pub num_layers: usize,

    /// The query heads.
    pub num_heads: usize,

    /// The key/value heads, every stack's.
    pub num_kv_heads: usize,

    /// The head width.
    pub head_dim: usize,

    /// The RMS norms' epsilon, every stack's.
    pub rms_eps: f64,

    /// The rotary base, every stack's.
    pub rope_theta: f64,

    /// The positions the rotary embedding is extended to (`LongRoPE`'s
    /// context).
    pub max_pos: usize,

    /// The positions it was trained at (`LongRoPE`'s original context).
    pub rope_orig_max_pos: usize,

    /// `LongRoPE`'s factors within the original context, one per frequency
    /// pair.
    pub rope_short_factor: Vec<f64>,

    /// `LongRoPE`'s factors past it.
    pub rope_long_factor: Vec<f64>,

    /// The residual language model's layers.
    pub residual_layers: usize,

    /// Whether the residual language model leaves its queries and keys
    /// unrotated.
    pub residual_no_rope: bool,
}

/// The `encoder` or `flow` section of Caramel-2's `config.json`: a local
/// stack's geometry; its key/value heads, epsilon and rotary embedding are
/// the backbone's.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct CaramelLocalStackMirror {
    /// The width.
    pub hidden_size: usize,

    /// The feed-forward's hidden width.
    pub intermediate_size: usize,

    /// The layers.
    pub num_layers: usize,

    /// The query heads.
    pub num_heads: usize,

    /// The head width.
    pub head_dim: usize,
}

impl CaramelConfigMirror {
    /// A `config.json`'s text.
    ///
    /// # Errors
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed), with the
    /// parser's error as its cause, when it does not fit the schema.
    pub fn from_json_str(json: &str) -> BunsenResult<Self> {
        serde_json::from_str(json)
            .or_category(BunsenErrorCategory::Malformed, "a Caramel config.json")
    }

    /// The `config.json` at `path`; every error names the file.
    ///
    /// # Errors
    /// When the file can't be read, and as
    /// [`from_json_str`](Self::from_json_str).
    pub fn from_path(path: &Path) -> BunsenResult<Self> {
        let json = std::fs::read_to_string(path).map_err(sys_at("read", path))?;
        Self::from_json_str(&json).map_err(|e| e.context(path.display()))
    }

    /// The geometry of a stack, `section` (the backbone's, or a local
    /// stack's: its widths, layers and heads, and the vocabulary `n_vocab`),
    /// with the backbone's key/value heads, epsilon, base and `LongRoPE`, as
    /// caramel.py builds every stack.
    fn stack_lm(
        &self,
        n_vocab: usize,
        section: &CaramelLocalStackMirror,
    ) -> AttentionLmContractConfig {
        let b = &self.backbone;
        AttentionLmContractConfig::new(
            n_vocab,
            section.hidden_size,
            section.num_layers,
            section.num_heads,
            b.num_kv_heads,
            section.head_dim,
            section.intermediate_size,
        )
        .with_rms_eps(b.rms_eps)
        .with_rope_theta(b.rope_theta)
        .with_rope_scaling(RopeScaling::long_rope(
            b.rope_short_factor.clone(),
            b.rope_long_factor.clone(),
            b.rope_orig_max_pos,
            b.max_pos,
        ))
    }

    /// The base language model's geometry: the `backbone` section.
    pub fn backbone_lm(&self) -> AttentionLmContractConfig {
        let b = &self.backbone;
        let section = CaramelLocalStackMirror {
            hidden_size: b.hidden_size,
            intermediate_size: b.intermediate_size,
            num_layers: b.num_layers,
            num_heads: b.num_heads,
            head_dim: b.head_dim,
        };
        self.stack_lm(b.vocab_size, &section)
    }

    /// The language models' config: the base model's geometry, the residual
    /// model's layers and rotary, the quantization, and the local stacks'
    /// widths.
    pub fn backbone_config(&self) -> VoxCpmBackboneConfig {
        VoxCpmBackboneConfig::new(
            self.backbone_lm(),
            self.backbone.residual_layers,
            self.fsq_dim,
            self.fsq_scale,
            self.encoder.hidden_size,
            self.flow.hidden_size,
        )
        .with_residual_rope(!self.backbone.residual_no_rope)
    }

    /// The local encoder's config: the `encoder` section.
    pub fn local_encoder_config(&self) -> VoxCpmLocalEncoderConfig {
        VoxCpmLocalEncoderConfig::new(self.stack_lm(0, &self.encoder), self.feat_dim)
    }

    /// The local diffusion transformer's config: the `flow` section.
    pub fn local_dit_config(&self) -> VoxCpmLocalDitConfig {
        VoxCpmLocalDitConfig::new(self.stack_lm(0, &self.flow), self.feat_dim)
    }

    /// The whole model's config: the parts', the patch size and
    /// `max_length`.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) when the
    /// parts do not join ([`VoxCpmModelConfig::try_check`]).
    pub fn model_config(&self) -> BunsenResult<VoxCpmModelConfig> {
        let config = VoxCpmModelConfig::new(
            self.backbone_config(),
            self.local_encoder_config(),
            self.local_dit_config(),
            self.patch_size,
            self.max_length,
        );
        config.try_check()?;
        Ok(config)
    }

    /// The vocoder's config: latents of `feat_dim`, blocks of
    /// `vocoder_rates`, from `width`, which the config does not state (the
    /// vocoder file's input pointwise convolution's output channels, `in1.w`'s
    /// first axis; caramel.py reads every width from the file).
    pub fn vocoder_config(
        &self,
        width: usize,
    ) -> VoxCpmVocoderConfig {
        VoxCpmVocoderConfig::new(self.feat_dim, width, self.vocoder_rates.clone())
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::{
        kits::speech::tts::voxcpm::blocks::{
            VoxCpmBackboneMeta,
            VoxCpmModelMeta,
        },
        support::testing::testdata,
    };

    /// The toy's `config.json` lowers to the geometry caramel.py builds: the
    /// backbone's key/value heads, epsilon and `LongRoPE` in every stack, the
    /// local stacks without a vocabulary, the residual model unrotated.
    #[test]
    fn test_toy_config() {
        let mirror = CaramelConfigMirror::from_path(&testdata!("voxcpm/toy.config.json")).unwrap();
        assert_eq!(mirror.model, "caramel-2-toy");
        assert_eq!(mirror.sample_rate, 150);
        let config = mirror.model_config().unwrap();
        assert_eq!(config.patch_size(), 2);
        assert_eq!(config.feat_dim(), 8);
        assert_eq!(config.max_length(), 48);
        let backbone = &config.backbone;
        assert_eq!(
            [
                backbone.n_vocab(),
                backbone.d_model(),
                backbone.base_layers(),
                backbone.residual_layers(),
                backbone.fsq_dim(),
                backbone.encoder_width(),
                backbone.dit_width(),
            ],
            [128, 32, 2, 2, 8, 16, 24]
        );
        assert!(!backbone.residual_rope);
        assert_eq!(backbone.fsq_scale, 9);
        for (lm, [vocab, width, layers, d_ff]) in [
            (&backbone.lm, [128, 32, 2, 48]),
            (&config.local_encoder.lm, [0, 16, 2, 24]),
            (&config.local_dit.lm, [0, 24, 3, 40]),
        ] {
            assert_eq!(
                [
                    lm.n_vocab,
                    lm.d_model,
                    lm.n_layers,
                    lm.d_ff,
                    lm.n_heads,
                    lm.n_kv_heads,
                    lm.head_dim
                ],
                [vocab, width, layers, d_ff, 4, 2, 8]
            );
            assert_eq!(lm.rms_eps, 1e-5);
            assert_eq!(lm.rope_theta, 1e4);
            assert_eq!(
                lm.rope_scaling,
                RopeScaling::long_rope(
                    vec![1.0, 1.25, 2.0, 3.5],
                    vec![1.0, 1.5, 3.0, 6.0],
                    1024,
                    4096
                )
            );
        }
        let vocoder = mirror.vocoder_config(16);
        assert_eq!(
            (vocoder.latent_width, vocoder.width, vocoder.rates.clone()),
            (8, 16, vec![3, 2])
        );
        assert!(vocoder.depthwise && vocoder.block_affine);
    }

    /// A config whose parts do not join is refused; one that does not fit
    /// the schema is malformed.
    #[test]
    fn test_refused() {
        let json = std::fs::read_to_string(testdata!("voxcpm/toy.config.json")).unwrap();
        let mut mirror = CaramelConfigMirror::from_json_str(&json).unwrap();
        mirror.patch_size = 0;
        assert_eq!(
            mirror.model_config().unwrap_err().category(),
            BunsenErrorCategory::Constraint
        );
        let err = CaramelConfigMirror::from_json_str(&json.replace("\"backbone\"", "\"lm\""))
            .unwrap_err();
        assert_eq!(err.category(), BunsenErrorCategory::Malformed);
    }
}
