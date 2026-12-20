//! The vision encoder's transformer, of either kind.

use alloc::vec::Vec;

use burn::{
    config::Config,
    module::Module,
    prelude::Tensor,
    tensor::Device,
};

use crate::{
    blocks::{
        norm::BunsenNormalization,
        transformers::{
            decoders::stack::{
                DecoderStack,
                DecoderStackMeta,
                DecoderStackStructureConfig,
            },
            encoders::cross_covariance::{
                CrossCovarianceStack,
                CrossCovarianceStackConfig,
            },
        },
    },
    burner::module::{
        CanonicalKeys,
        ModuleInit,
        Rekey,
    },
    errors::{
        BunsenResult,
        ConstraintError,
    },
};

/// A vision encoder's transformer: the config of a [`VisionEncoderStack`].
///
/// A seam: each kind is a stack of its own.
///
/// ## Discussion
///
/// The `ViT` families' is a [`Decoder`](Self::Decoder) stack, `XCiT`'s a
/// [`CrossCovariance`](Self::CrossCovariance) one. timm names the decoder
/// stack's input norm `norm_pre`.
// A decoder stack's config outweighs a cross-covariance one's; a model holds
// one, so the size gap costs nothing worth a box.
#[derive(Config, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum VisionEncoderStackConfig {
    /// Bidirectional, unrotated decoder layers (the position embedding is
    /// absolute), an input norm when the model normalises the tokens before
    /// the first layer, and the final norm (`Identity`
    /// when the head normalises after its pool, or a class-attention tail
    /// follows).
    Decoder(DecoderStackStructureConfig),

    /// Cross-covariance blocks over the patch grid, no final norm: the
    /// tokens are the patches alone.
    CrossCovariance(CrossCovarianceStackConfig),
}

impl From<DecoderStackStructureConfig> for VisionEncoderStackConfig {
    fn from(config: DecoderStackStructureConfig) -> Self {
        Self::Decoder(config)
    }
}

impl From<CrossCovarianceStackConfig> for VisionEncoderStackConfig {
    fn from(config: CrossCovarianceStackConfig) -> Self {
        Self::CrossCovariance(config)
    }
}

impl VisionEncoderStackConfig {
    /// The token width.
    pub fn d_model(&self) -> usize {
        match self {
            Self::Decoder(stack) => stack.d_model(),
            Self::CrossCovariance(stack) => stack.d_model(),
        }
    }

    /// The layers.
    pub fn n_layers(&self) -> usize {
        match self {
            Self::Decoder(stack) => stack.n_layers(),
            Self::CrossCovariance(stack) => stack.n_layers(),
        }
    }

    /// The decoder stack, if it is one.
    pub fn decoder(&self) -> Option<&DecoderStackStructureConfig> {
        match self {
            Self::Decoder(stack) => Some(stack),
            Self::CrossCovariance(_) => None,
        }
    }

    /// The decoder stack, if it is one, to change.
    pub fn decoder_mut(&mut self) -> Option<&mut DecoderStackStructureConfig> {
        match self {
            Self::Decoder(stack) => Some(stack),
            Self::CrossCovariance(_) => None,
        }
    }

    /// The decoder stack, to change: what a policy that adjusts a vision
    /// encoder's layers takes.
    ///
    /// # Errors
    /// A [`ConstraintError`] when the stack is not a decoder stack.
    pub fn try_decoder_mut(&mut self) -> BunsenResult<&mut DecoderStackStructureConfig> {
        self.decoder_mut().ok_or_else(|| {
            ConstraintError::custom(
                "VisionEncoderStackConfig",
                "stack",
                "a decoder stack, which a cross-covariance stack is not",
            )
            .into()
        })
    }
}

impl ModuleInit<VisionEncoderStack> for VisionEncoderStackConfig {
    /// Builds the stack.
    ///
    /// # Errors
    ///
    /// As the stack's `try_init`.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<VisionEncoderStack> {
        Ok(match self {
            Self::Decoder(stack) => VisionEncoderStack::Decoder(stack.try_init(device)?),
            Self::CrossCovariance(stack) => {
                VisionEncoderStack::CrossCovariance(stack.try_init(device)?)
            }
        })
    }
}

/// A vision encoder's transformer. Built by [`VisionEncoderStackConfig`].
///
/// Its record is the stack's own, under no name of the kind's.
#[derive(Module, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum VisionEncoderStack {
    /// A decoder stack, run bidirectionally.
    Decoder(DecoderStack),

    /// A cross-covariance stack over the patch grid.
    CrossCovariance(CrossCovarianceStack),
}

/// The decoder stack's canonical names; a cross-covariance stack's are its
/// own.
impl CanonicalKeys for VisionEncoderStack {
    fn canonical_rekey(&self) -> Rekey {
        match self {
            Self::Decoder(stack) => stack.canonical_rekey(),
            Self::CrossCovariance(_) => Rekey::keep_rest(),
        }
    }
}

impl VisionEncoderStack {
    /// The token width.
    pub fn d_model(&self) -> usize {
        match self {
            Self::Decoder(stack) => stack.d_model(),
            Self::CrossCovariance(stack) => stack.d_model(),
        }
    }

    /// The layers.
    pub fn n_layers(&self) -> usize {
        match self {
            Self::Decoder(stack) => stack.n_layers(),
            Self::CrossCovariance(stack) => stack.n_layers(),
        }
    }

    /// The decoder stack, if it is one.
    pub fn decoder(&self) -> Option<&DecoderStack> {
        match self {
            Self::Decoder(stack) => Some(stack),
            Self::CrossCovariance(_) => None,
        }
    }

    /// The final norm [`forward`](Self::forward) ends with: a decoder
    /// stack's (`Identity` when the head normalises after its pool); `None`
    /// for a cross-covariance stack, which has none.
    pub fn final_norm(&self) -> Option<&BunsenNormalization> {
        match self {
            Self::Decoder(stack) => Some(&stack.norm),
            Self::CrossCovariance(_) => None,
        }
    }

    /// The stack over `tokens`, its final norm too.
    ///
    /// # Arguments
    ///
    /// - `tokens`: `[batch, prefix + grid_h * grid_w, d_model]`, the patches
    ///   row by row; a cross-covariance stack takes no prefix.
    /// - `grid`: `[grid_h, grid_w]`, the patch grid.
    ///
    /// # Returns
    ///
    /// `tokens`' shape.
    pub fn forward(
        &self,
        tokens: Tensor<3>,
        grid: [usize; 2],
    ) -> Tensor<3> {
        match self {
            Self::Decoder(stack) => stack.encoder_forward(tokens, None),
            Self::CrossCovariance(stack) => stack.forward(tokens, grid),
        }
    }

    /// Each layer's output, before any final norm.
    ///
    /// # Arguments
    ///
    /// As [`forward`](Self::forward).
    ///
    /// # Returns
    ///
    /// `n_layers` tensors of `tokens`' shape.
    pub fn layer_outputs(
        &self,
        tokens: Tensor<3>,
        grid: [usize; 2],
    ) -> Vec<Tensor<3>> {
        match self {
            Self::Decoder(stack) => stack.encoder_forward_layers(tokens, None).1,
            Self::CrossCovariance(stack) => stack.forward_layers(tokens, grid).1,
        }
    }
}
