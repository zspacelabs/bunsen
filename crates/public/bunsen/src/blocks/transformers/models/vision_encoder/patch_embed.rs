//! The vision encoder's patch embedding: a strided patch conv or a conv stem.

use burn::{
    config::Config,
    module::Module,
    prelude::Tensor,
    tensor::Device,
};

use crate::{
    blocks::images::patching::{
        conv_patch_embed::{
            ConvPatchEmbed,
            ConvPatchEmbedConfig,
        },
        patch_embed::{
            PatchEmbed,
            PatchEmbedConfig,
            PatchEmbedMeta,
        },
    },
    burner::module::{
        CanonicalKeys,
        ModuleInit,
        Rekey,
    },
    errors::BunsenResult,
};

/// A vision encoder's patch embedding: the config of a [`VisionPatchEmbed`].
///
/// A seam: each kind is a patch embedding of its own, and implements
/// [`PatchEmbedMeta`].
///
/// ## Discussion
///
/// The `ViT` families' is a [`Patches`](Self::Patches) conv, `XCiT`'s a
/// [`ConvStem`](Self::ConvStem). The kinds are timm's `PatchEmbed` and
/// `XCiT`'s `ConvPatchEmbed`.
#[derive(Config, Debug)]
pub enum VisionPatchEmbedConfig {
    /// A strided conv of the patch size.
    Patches(PatchEmbedConfig),

    /// A conv stem whose stride is the patch size.
    ConvStem(ConvPatchEmbedConfig),
}

impl From<PatchEmbedConfig> for VisionPatchEmbedConfig {
    fn from(config: PatchEmbedConfig) -> Self {
        Self::Patches(config)
    }
}

impl From<ConvPatchEmbedConfig> for VisionPatchEmbedConfig {
    fn from(config: ConvPatchEmbedConfig) -> Self {
        Self::ConvStem(config)
    }
}

impl PatchEmbedMeta for VisionPatchEmbedConfig {
    fn input_resolution(&self) -> [usize; 2] {
        match self {
            Self::Patches(config) => config.input_resolution(),
            Self::ConvStem(config) => config.input_resolution(),
        }
    }

    fn d_input(&self) -> usize {
        match self {
            Self::Patches(config) => config.d_input(),
            Self::ConvStem(config) => config.d_input(),
        }
    }

    fn patch_size(&self) -> usize {
        match self {
            Self::Patches(config) => config.patch_size(),
            Self::ConvStem(config) => config.patch_size(),
        }
    }

    fn d_output(&self) -> usize {
        match self {
            Self::Patches(config) => config.d_output(),
            Self::ConvStem(config) => config.d_output(),
        }
    }

    fn enable_patch_norm(&self) -> bool {
        match self {
            Self::Patches(config) => config.enable_patch_norm(),
            Self::ConvStem(config) => config.enable_patch_norm(),
        }
    }
}

impl VisionPatchEmbedConfig {
    /// Checks the patch embedding's geometry.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    ///
    /// As the kind's `try_validate`.
    pub fn try_validate(&self) -> BunsenResult<()> {
        match self {
            Self::Patches(config) => config.try_validate(),
            Self::ConvStem(config) => config.try_validate(),
        }
    }
}

impl ModuleInit<VisionPatchEmbed> for VisionPatchEmbedConfig {
    /// Builds the patch embedding.
    ///
    /// # Errors
    ///
    /// As the kind's `try_init`.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<VisionPatchEmbed> {
        Ok(match self {
            Self::Patches(config) => VisionPatchEmbed::Patches(config.try_init(device)?),
            Self::ConvStem(config) => VisionPatchEmbed::ConvStem(config.try_init(device)?),
        })
    }
}

/// A vision encoder's patch embedding. Built by [`VisionPatchEmbedConfig`].
///
/// Implements [`PatchEmbedMeta`]. Its record is the kind's own, under no
/// name of the kind's.
#[derive(Module, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum VisionPatchEmbed {
    /// A strided conv of the patch size.
    Patches(PatchEmbed),

    /// A conv stem.
    ConvStem(ConvPatchEmbed),
}

/// A conv stem's canonical names; a patch conv's paths are its own.
impl CanonicalKeys for VisionPatchEmbed {
    fn canonical_rekey(&self) -> Rekey {
        match self {
            Self::Patches(_) => Rekey::keep_rest(),
            Self::ConvStem(embed) => embed.canonical_rekey(),
        }
    }
}

impl PatchEmbedMeta for VisionPatchEmbed {
    fn input_resolution(&self) -> [usize; 2] {
        match self {
            Self::Patches(embed) => embed.input_resolution(),
            Self::ConvStem(embed) => embed.input_resolution(),
        }
    }

    fn d_input(&self) -> usize {
        match self {
            Self::Patches(embed) => embed.d_input(),
            Self::ConvStem(embed) => embed.d_input(),
        }
    }

    fn patch_size(&self) -> usize {
        match self {
            Self::Patches(embed) => embed.patch_size(),
            Self::ConvStem(embed) => embed.patch_size(),
        }
    }

    fn d_output(&self) -> usize {
        match self {
            Self::Patches(embed) => embed.d_output(),
            Self::ConvStem(embed) => embed.d_output(),
        }
    }

    fn enable_patch_norm(&self) -> bool {
        match self {
            Self::Patches(embed) => embed.enable_patch_norm(),
            Self::ConvStem(embed) => embed.enable_patch_norm(),
        }
    }
}

impl VisionPatchEmbed {
    /// The patch tokens of `images`.
    ///
    /// # Arguments
    ///
    /// - `images`: `[batch, d_input, height, width]`, at the input resolution.
    ///
    /// # Returns
    ///
    /// `[batch, patches_height * patches_width, d_output]`, row by row.
    pub fn forward(
        &self,
        images: Tensor<4>,
    ) -> Tensor<3> {
        match self {
            Self::Patches(embed) => embed.forward(images),
            Self::ConvStem(embed) => embed.forward(images),
        }
    }

    /// The strided patch conv, if it is one.
    pub fn patches(&self) -> Option<&PatchEmbed> {
        match self {
            Self::Patches(embed) => Some(embed),
            Self::ConvStem(_) => None,
        }
    }
}
