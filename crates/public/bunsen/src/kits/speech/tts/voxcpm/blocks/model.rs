//! [`VoxCpmModel`]: the language models and the local stacks, one model.

use alloc::string::ToString;

use burn::{
    config::Config,
    module::Module,
    prelude::Device,
};

use super::{
    VoxCpmBackbone,
    VoxCpmBackboneConfig,
    VoxCpmBackboneMeta,
    VoxCpmLocalDit,
    VoxCpmLocalDitConfig,
    VoxCpmLocalDitMeta,
    VoxCpmLocalEncoder,
    VoxCpmLocalEncoderConfig,
    VoxCpmLocalEncoderMeta,
};
use crate::{
    burner::module::{
        CanonicalKeys,
        ModuleInit,
        Rekey,
    },
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
    },
};

/// Common meta for [`VoxCpmModel`] and its config.
pub trait VoxCpmModelMeta {
    /// The latents a patch holds, `P`.
    fn patch_size(&self) -> usize;

    /// The latent width, `F`.
    fn feat_dim(&self) -> usize;

    /// The most positions a decode's caches hold: a voice's prefix, the text
    /// and every patch.
    fn max_length(&self) -> usize;
}

/// Config for [`VoxCpmModel`].
#[derive(Config, Debug)]
pub struct VoxCpmModelConfig {
    /// The language models, their joins and the stop head.
    pub backbone: VoxCpmBackboneConfig,

    /// The local encoder (`LocEnc`).
    pub local_encoder: VoxCpmLocalEncoderConfig,

    /// The local diffusion transformer (`LocDiT`).
    pub local_dit: VoxCpmLocalDitConfig,

    /// The latents a patch holds, `P`.
    pub patch_size: usize,

    /// The most positions a decode's caches hold (`max_length`).
    pub max_length: usize,
}

impl VoxCpmModelConfig {
    /// Checks that the parts join: the backbone reads the local encoder's
    /// rows and writes `mu` at the local diffusion transformer's width, both
    /// local stacks read one latent width, and the patch and the cache
    /// positions are not empty.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) at the
    /// first that does not.
    pub fn try_check(&self) -> BunsenResult<()> {
        const OWNER: &str = "VoxCpmModelConfig";
        let relation =
            |field: &'static str, lhs: (&'static str, usize), rhs: (&'static str, usize)| {
                ConstraintError::new(
                    OWNER,
                    field,
                    Rule::Relation {
                        lhs: (lhs.0.into(), lhs.1.to_string()),
                        op: "==",
                        rhs: (rhs.0.into(), rhs.1.to_string()),
                    },
                )
            };
        let pairs = [
            (
                "backbone.encoder_width",
                ("backbone.encoder_width", self.backbone.encoder_width()),
                ("local_encoder.d_model", self.local_encoder.d_model()),
            ),
            (
                "backbone.dit_width",
                ("backbone.dit_width", self.backbone.dit_width()),
                ("local_dit.d_model", self.local_dit.d_model()),
            ),
            (
                "local_dit.feat_dim",
                ("local_dit.feat_dim", self.local_dit.feat_dim()),
                ("local_encoder.feat_dim", self.local_encoder.feat_dim()),
            ),
        ];
        for (field, lhs, rhs) in pairs {
            if lhs.1 != rhs.1 {
                return Err(relation(field, lhs, rhs).into());
            }
        }
        for (field, value) in [
            ("patch_size", self.patch_size),
            ("max_length", self.max_length),
        ] {
            if value == 0 {
                return Err(ConstraintError::zero_or_empty(OWNER, field).into());
            }
        }
        Ok(())
    }
}

impl VoxCpmModelMeta for VoxCpmModelConfig {
    fn patch_size(&self) -> usize {
        self.patch_size
    }

    fn feat_dim(&self) -> usize {
        self.local_encoder.feat_dim()
    }

    fn max_length(&self) -> usize {
        self.max_length
    }
}

impl ModuleInit<VoxCpmModel> for VoxCpmModelConfig {
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for parts
    /// that do not join ([`try_check`](VoxCpmModelConfig::try_check)); as the
    /// parts' builds.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<VoxCpmModel> {
        self.try_check()?;
        Ok(VoxCpmModel {
            backbone: self.backbone.try_init(device)?,
            local_encoder: self.local_encoder.try_init(device)?,
            local_dit: self.local_dit.try_init(device)?,
            patch_size: self.patch_size,
            max_length: self.max_length,
        })
    }
}

/// A `VoxCPM` model: the language models ([`backbone`](Self::backbone)), the
/// local encoder that feeds each patch back to them
/// ([`local_encoder`](Self::local_encoder)), and the local diffusion
/// transformer that solves each patch from noise
/// ([`local_dit`](Self::local_dit)).
///
/// A take runs them patch by patch
/// ([`VoxCpmTake`](crate::kits::speech::tts::voxcpm::VoxCpmTake)).
#[derive(Module, Debug)]
pub struct VoxCpmModel {
    /// The language models, their joins and the stop head.
    pub backbone: VoxCpmBackbone,

    /// The local encoder (`LocEnc`).
    pub local_encoder: VoxCpmLocalEncoder,

    /// The local diffusion transformer (`LocDiT`).
    pub local_dit: VoxCpmLocalDit,

    /// The latents a patch holds, `P`.
    #[module(skip)]
    pub patch_size: usize,

    /// The most positions a decode's caches hold.
    #[module(skip)]
    pub max_length: usize,
}

impl VoxCpmModelMeta for VoxCpmModel {
    fn patch_size(&self) -> usize {
        self.patch_size
    }

    fn feat_dim(&self) -> usize {
        self.local_encoder.feat_dim()
    }

    fn max_length(&self) -> usize {
        self.max_length
    }
}

impl CanonicalKeys for VoxCpmModel {
    fn canonical_rekey(&self) -> Rekey {
        Rekey::keep_rest()
            .mount_canonical("backbone.", &self.backbone)
            .mount_canonical("local_encoder.", &self.local_encoder)
            .mount_canonical("local_dit.", &self.local_dit)
    }
}

#[cfg(test)]
mod tests {
    use serial_test::serial;

    use super::*;
    use crate::{
        errors::BunsenErrorCategory,
        kits::language::generation::attention_lm::AttentionLmContractConfig,
        support::testing::{
            assert_meta,
            guarded_performance_device,
        },
    };

    fn config() -> VoxCpmModelConfig {
        let lm = |vocab, width| {
            AttentionLmContractConfig::new(vocab, width, 2, 4, 2, 8, 24).with_rms_eps(1e-5)
        };
        VoxCpmModelConfig::new(
            VoxCpmBackboneConfig::new(lm(11, 16), 2, 4, 2, 12, 10),
            VoxCpmLocalEncoderConfig::new(lm(0, 12), 6),
            VoxCpmLocalDitConfig::new(lm(0, 10), 6),
            2,
            40,
        )
    }

    /// The config and the module answer the meta alike; the parts are built
    /// from their configs.
    #[test]
    #[serial]
    fn test_geometry() {
        let (device, _memory) = guarded_performance_device();
        let config = config();
        let model = config.init(&device);
        assert_meta!([config, model] => {
            patch_size: 2,
            feat_dim: 6,
            max_length: 40,
        });
        assert_eq!(model.backbone.encoder_width(), 12);
        assert_eq!(model.local_dit.d_model(), 10);
    }

    /// Parts that do not join are refused.
    #[test]
    fn test_parts_join() {
        let mut config = config();
        config.backbone.dit_width = 12;
        let err = config.try_check().unwrap_err();
        assert_eq!(err.category(), BunsenErrorCategory::Constraint);
        assert!(err.to_string().contains("backbone.dit_width"), "{err}");

        let mut config = self::config();
        config.local_dit.feat_dim = 5;
        assert!(config.try_check().is_err());

        let mut config = self::config();
        config.patch_size = 0;
        assert!(config.try_check().is_err());
    }
}
