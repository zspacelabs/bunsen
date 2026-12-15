//! `MapStep1d`: one step of a `MapSeq1d`.

use alloc::vec::Vec;

use burn::{
    config::Config,
    module::Module,
    prelude::Tensor,
    tensor::Device,
};

use crate::{
    blocks::conv::{
        ConvBlock1d,
        ConvBlock1dConfig,
        ConvBlock1dMeta,
    },
    burner::module::ModuleInit,
    errors::BunsenResult,
};

/// [`MapStep1d`] Meta: a step's channels and geometry.
///
/// Implemented by [`MapStep1dConfig`] and [`MapStep1d`];
/// [`MapSeq1dMeta`](super::MapSeq1dMeta) folds it through a sequence.
pub trait MapStep1dMeta {
    /// The input channels the step requires; `None` when it takes any.
    fn in_channels(&self) -> Option<usize>;

    /// The output channels for an input of `in_channels` channels.
    fn out_channels_for(
        &self,
        in_channels: usize,
    ) -> usize;

    /// The stride.
    fn stride(&self) -> usize;

    /// Predicts the output length for an input length.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) if the input has
    /// no legal output (a kernel that does not fit the padded input).
    fn try_output_length(
        &self,
        input_length: usize,
    ) -> BunsenResult<usize>;
}

/// [`MapStep1d`] Config.
#[derive(Config, Debug)]
pub enum MapStep1dConfig {
    /// A conv / norm / activation block.
    Conv(ConvBlock1dConfig),
}

impl MapStep1dMeta for MapStep1dConfig {
    fn in_channels(&self) -> Option<usize> {
        match self {
            Self::Conv(c) => Some(ConvBlock1dMeta::in_channels(c)),
        }
    }

    fn out_channels_for(
        &self,
        _in_channels: usize,
    ) -> usize {
        match self {
            Self::Conv(c) => ConvBlock1dMeta::out_channels(c),
        }
    }

    fn stride(&self) -> usize {
        match self {
            Self::Conv(c) => ConvBlock1dMeta::stride(c)[0],
        }
    }

    fn try_output_length(
        &self,
        input_length: usize,
    ) -> BunsenResult<usize> {
        match self {
            Self::Conv(c) => ConvBlock1dMeta::try_output_length(c, input_length),
        }
    }
}

impl ModuleInit<MapStep1d> for MapStep1dConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<MapStep1d> {
        Ok(match self {
            Self::Conv(c) => MapStep1d::Conv(c.try_init(device)?),
        })
    }
}

/// One step of a [`MapSeq1d`](super::MapSeq1d): a conv block.
///
/// Built by [`MapStep1dConfig`].
/// Implements [`MapStep1dMeta`].
#[derive(Module, Debug)]
pub enum MapStep1d {
    /// A conv / norm / activation block.
    Conv(ConvBlock1d),
}

impl MapStep1dMeta for MapStep1d {
    fn in_channels(&self) -> Option<usize> {
        match self {
            Self::Conv(b) => Some(ConvBlock1dMeta::in_channels(b)),
        }
    }

    fn out_channels_for(
        &self,
        _in_channels: usize,
    ) -> usize {
        match self {
            Self::Conv(b) => ConvBlock1dMeta::out_channels(b),
        }
    }

    fn stride(&self) -> usize {
        match self {
            Self::Conv(b) => ConvBlock1dMeta::stride(b)[0],
        }
    }

    fn try_output_length(
        &self,
        input_length: usize,
    ) -> BunsenResult<usize> {
        match self {
            Self::Conv(b) => ConvBlock1dMeta::try_output_length(b, input_length),
        }
    }
}

impl MapStep1d {
    /// Applies the step.
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, channels, length]`.
    ///
    /// # Returns
    ///
    /// `[batch, out_channels, out_length]`, as [`MapStep1dMeta`] predicts.
    pub fn forward(
        &self,
        input: Tensor<3>,
    ) -> Tensor<3> {
        match self {
            Self::Conv(b) => b.forward(input),
        }
    }
}

/// The steps' metas, for a sequence's fold.
pub(crate) fn step_metas<T: MapStep1dMeta>(steps: &[T]) -> Vec<&dyn MapStep1dMeta> {
    steps.iter().map(|s| s as &dyn MapStep1dMeta).collect()
}
