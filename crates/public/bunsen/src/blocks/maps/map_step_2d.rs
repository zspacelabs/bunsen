//! `MapStep2d`: one step of a `MapSeq2d`.

use alloc::vec::Vec;

use burn::{
    config::Config,
    module::Module,
    nn::{
        PaddingConfig2d,
        pool::{
            MaxPool2d,
            MaxPool2dConfig,
        },
    },
    prelude::Tensor,
    tensor::Device,
};

use crate::{
    blocks::conv::{
        ConvBlock2d,
        ConvBlock2dConfig,
        ConvBlock2dMeta,
    },
    burner::module::ModuleInit,
    errors::{
        BunsenError,
        BunsenResult,
    },
    ops::conv::try_conv_output_shape,
};

/// [`MapStep2d`] Meta: a step's channels and geometry.
///
/// Implemented by [`MapStep2dConfig`] and [`MapStep2d`];
/// [`MapSeq2dMeta`](super::MapSeq2dMeta) folds it through a sequence.
pub trait MapStep2dMeta {
    /// The input channels the step requires; `None` when it takes any (a
    /// pool).
    fn in_channels(&self) -> Option<usize>;

    /// The output channels for an input of `in_channels` channels.
    fn out_channels_for(
        &self,
        in_channels: usize,
    ) -> usize;

    /// The stride; `[height, width]`.
    fn stride(&self) -> [usize; 2];

    /// Predicts the output resolution for an input resolution.
    ///
    /// # Errors
    ///
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal) if the input has
    /// no legal output (a kernel that does not fit the padded input).
    fn try_output_resolution(
        &self,
        input_resolution: [usize; 2],
    ) -> BunsenResult<[usize; 2]>;
}

/// [`MapStep2d`] Config.
#[derive(Config, Debug)]
pub enum MapStep2dConfig {
    /// A conv / norm / activation block.
    Conv(ConvBlock2dConfig),

    /// A max pool (no parameters).
    MaxPool(MaxPool2dConfig),
}

/// A max pool's total padding, `[height, width]`; refuses what a step's
/// geometry does not predict (ceil mode, SAME padding).
fn max_pool_padding(
    padding: &PaddingConfig2d,
    ceil_mode: bool,
) -> BunsenResult<[usize; 2]> {
    if ceil_mode {
        return Err(BunsenError::unsupported("a max pool step in ceil mode"));
    }
    match padding {
        PaddingConfig2d::Valid => Ok([0, 0]),
        PaddingConfig2d::Explicit(top, left, bottom, right) => Ok([top + bottom, left + right]),
        PaddingConfig2d::Same => Err(BunsenError::unsupported("a SAME-padded max pool step")),
    }
}

/// The output resolution of a max pool over `input`.
fn max_pool_resolution(
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: &PaddingConfig2d,
    dilation: [usize; 2],
    ceil_mode: bool,
    input: [usize; 2],
) -> BunsenResult<[usize; 2]> {
    let pad = max_pool_padding(padding, ceil_mode)?;
    try_conv_output_shape(
        [input[0] + pad[0], input[1] + pad[1]],
        kernel,
        stride,
        [0, 0],
        dilation,
    )
}

impl MapStep2dMeta for MapStep2dConfig {
    fn in_channels(&self) -> Option<usize> {
        match self {
            Self::Conv(c) => Some(ConvBlock2dMeta::in_channels(c)),
            Self::MaxPool(_) => None,
        }
    }

    fn out_channels_for(
        &self,
        in_channels: usize,
    ) -> usize {
        match self {
            Self::Conv(c) => ConvBlock2dMeta::out_channels(c),
            Self::MaxPool(_) => in_channels,
        }
    }

    fn stride(&self) -> [usize; 2] {
        match self {
            Self::Conv(c) => ConvBlock2dMeta::stride(c),
            Self::MaxPool(c) => c.strides,
        }
    }

    fn try_output_resolution(
        &self,
        input_resolution: [usize; 2],
    ) -> BunsenResult<[usize; 2]> {
        match self {
            Self::Conv(c) => ConvBlock2dMeta::try_output_resolution(c, input_resolution),
            Self::MaxPool(c) => max_pool_resolution(
                c.kernel_size,
                c.strides,
                &c.padding,
                c.dilation,
                c.ceil_mode,
                input_resolution,
            ),
        }
    }
}

impl ModuleInit<MapStep2d> for MapStep2dConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<MapStep2d> {
        Ok(match self {
            Self::Conv(c) => MapStep2d::Conv(c.try_init(device)?),
            Self::MaxPool(c) => {
                max_pool_padding(&c.padding, c.ceil_mode)?;
                MapStep2d::MaxPool(c.init())
            }
        })
    }
}

/// One step of a [`MapSeq2d`](super::MapSeq2d): a conv block or a max pool.
///
/// Built by [`MapStep2dConfig`].
/// Implements [`MapStep2dMeta`].
#[derive(Module, Debug)]
// A few per sequence: the variants' size gap costs nothing worth a box.
#[allow(clippy::large_enum_variant)]
pub enum MapStep2d {
    /// A conv / norm / activation block.
    Conv(ConvBlock2d),

    /// A max pool (no parameters).
    MaxPool(MaxPool2d),
}

impl MapStep2dMeta for MapStep2d {
    fn in_channels(&self) -> Option<usize> {
        match self {
            Self::Conv(b) => Some(ConvBlock2dMeta::in_channels(b)),
            Self::MaxPool(_) => None,
        }
    }

    fn out_channels_for(
        &self,
        in_channels: usize,
    ) -> usize {
        match self {
            Self::Conv(b) => ConvBlock2dMeta::out_channels(b),
            Self::MaxPool(_) => in_channels,
        }
    }

    fn stride(&self) -> [usize; 2] {
        match self {
            Self::Conv(b) => ConvBlock2dMeta::stride(b),
            Self::MaxPool(p) => p.stride,
        }
    }

    fn try_output_resolution(
        &self,
        input_resolution: [usize; 2],
    ) -> BunsenResult<[usize; 2]> {
        match self {
            Self::Conv(b) => ConvBlock2dMeta::try_output_resolution(b, input_resolution),
            Self::MaxPool(p) => max_pool_resolution(
                p.kernel_size,
                p.stride,
                &p.padding,
                p.dilation,
                p.ceil_mode,
                input_resolution,
            ),
        }
    }
}

impl MapStep2d {
    /// Applies the step.
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, channels, height, width]`.
    ///
    /// # Returns
    ///
    /// `[batch, out_channels, out_height, out_width]`, as
    /// [`MapStep2dMeta`] predicts.
    pub fn forward(
        &self,
        input: Tensor<4>,
    ) -> Tensor<4> {
        match self {
            Self::Conv(b) => b.forward(input),
            Self::MaxPool(p) => p.forward(input),
        }
    }
}

/// The steps' metas, for a sequence's fold.
pub(crate) fn step_metas<T: MapStep2dMeta>(steps: &[T]) -> Vec<&dyn MapStep2dMeta> {
    steps.iter().map(|s| s as &dyn MapStep2dMeta).collect()
}
