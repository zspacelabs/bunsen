//! [`DacDecoder`]: a vocoder's decoder, its blocks and residual units, and their configs.

use alloc::{
    format,
    string::ToString,
    vec::Vec,
};

use burn::{
    config::Config,
    module::Param,
    prelude::*,
};

use crate::{
    blocks::{
        activation::{
            SnakeActivation,
            SnakeActivationConfig,
        },
        conv::{
            CausalConv1d,
            CausalConv1dConfig,
            CausalConv1dMeta,
            CausalConvTranspose1d,
            CausalConvTranspose1dConfig,
            CausalConvTranspose1dMeta,
        },
    },
    burner::module::ModuleInit,
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
    },
    ops::conv::{
        CausalConvStreamContext,
        CausalConvTransposeStreamContext,
    },
};

/// DAC's activation, `SnakeBeta` in its log-scale parameterization; its
/// channels are set per activation.
fn dac_snake() -> SnakeActivationConfig {
    SnakeActivationConfig::snake_beta_log_scale(0)
}

/// `config`'s activation over `channels` (`config`'s own channels
/// ignored).
fn snake(
    config: &SnakeActivationConfig,
    channels: usize,
    device: &Device,
) -> BunsenResult<SnakeActivation> {
    SnakeActivationConfig {
        channels,
        ..config.clone()
    }
    .try_init(device)
}

/// A causal convolution, `channels` `[in, out]` in `groups`, of `kernel`
/// taps spaced `dilation` apart.
fn causal_conv(
    channels: [usize; 2],
    kernel: usize,
    dilation: usize,
    groups: usize,
    device: &Device,
) -> BunsenResult<CausalConv1d> {
    CausalConv1dConfig::new(channels, kernel)
        .with_dilation(dilation)
        .with_groups(groups)
        .try_init(device)
}

/// One chunk through a stride-1 causal convolution's stream: every frame is
/// an output.
fn conv_stream(
    conv: &CausalConv1d,
    x: Tensor<3>,
    ctx: &mut CausalConvStreamContext,
) -> Tensor<3> {
    conv.forward_stream(x, ctx)
        .expect("a stride-1 causal convolution completes every frame")
}

/// Common meta for [`DacChannelAffine`] and [`DacChannelAffineConfig`].
pub trait DacChannelAffineMeta {
    /// The channels, `C`.
    fn channels(&self) -> usize;
}

/// Config for [`DacChannelAffine`].
#[derive(Config, Debug)]
pub struct DacChannelAffineConfig {
    /// The channels, `C`.
    pub channels: usize,
}

impl DacChannelAffineMeta for DacChannelAffineConfig {
    fn channels(&self) -> usize {
        self.channels
    }
}

/// The affine at the identity: a scale of 1 and a bias of 0.
impl ModuleInit<DacChannelAffine> for DacChannelAffineConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<DacChannelAffine> {
        Ok(DacChannelAffine {
            scale: Param::from_tensor(Tensor::ones([self.channels], device)),
            bias: Param::from_tensor(Tensor::zeros([self.channels], device)),
        })
    }
}

/// A learned affine per channel, `x · scale + bias`, over axis 1 of
/// `[B, C, T]`. Pointwise in time, so a stream needs no state for it.
///
/// Built by [`DacChannelAffineConfig`].
///
/// ## Discussion
///
/// A [`DacDecoderBlock`]'s
/// [`input_affine`](DacDecoderBlock::input_affine): `VoxCPM`'s vocoder folds
/// its sample-rate condition into one per block (`sr_scale`, `sr_bias`).
#[derive(Module, Debug)]
pub struct DacChannelAffine {
    /// The scale, `[C]`.
    pub scale: Param<Tensor<1>>,

    /// The bias, `[C]`.
    pub bias: Param<Tensor<1>>,
}

impl DacChannelAffineMeta for DacChannelAffine {
    fn channels(&self) -> usize {
        self.scale.dims()[0]
    }
}

impl DacChannelAffine {
    /// `[B, C, T]` to `[B, C, T]`.
    pub fn forward(
        &self,
        x: Tensor<3>,
    ) -> Tensor<3> {
        let c = self.channels();
        x * self.scale.val().reshape([1, c, 1]) + self.bias.val().reshape([1, c, 1])
    }
}

/// Common meta for [`DacResidualUnit`] and
/// [`DacResidualUnitConfig`].
pub trait DacResidualUnitMeta {
    /// The channels, `C`, in and out.
    fn channels(&self) -> usize;

    /// The dilated convolution's dilation.
    fn dilation(&self) -> usize;

    /// The dilated convolution's taps.
    fn kernel(&self) -> usize;

    /// The dilated convolution's channel groups: 1, dense; `C`, depthwise.
    fn groups(&self) -> usize;

    /// The pointwise convolution's taps.
    fn pointwise_kernel(&self) -> usize;
}

/// Config for [`DacResidualUnit`].
///
/// ## Discussion
///
/// The default taps and groups are DAC's; `VoxCPM`'s dilated convolution is
/// depthwise ([`groups`](Self::groups) of `C`).
#[derive(Config, Debug)]
pub struct DacResidualUnitConfig {
    /// The channels, `C`.
    pub channels: usize,

    /// The dilated convolution's dilation.
    pub dilation: usize,

    /// The dilated convolution's taps.
    #[config(default = 7)]
    pub kernel: usize,

    /// The pointwise convolution's taps.
    #[config(default = 1)]
    pub pointwise_kernel: usize,

    /// The dilated convolution's channel groups, dividing `C`: 1 (the
    /// default), dense; `C`, depthwise.
    #[config(default = 1)]
    pub groups: usize,
}

impl DacResidualUnitMeta for DacResidualUnitConfig {
    fn channels(&self) -> usize {
        self.channels
    }

    fn dilation(&self) -> usize {
        self.dilation
    }

    fn kernel(&self) -> usize {
        self.kernel
    }

    fn groups(&self) -> usize {
        self.groups
    }

    fn pointwise_kernel(&self) -> usize {
        self.pointwise_kernel
    }
}

impl DacResidualUnitConfig {
    /// The unit, each activation `activation`'s, over `C` (`activation`'s
    /// own channels ignored): as a [`DacDecoder`] builds its units, with its
    /// [`snake`](DacDecoderConfig::snake).
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for
    /// groups that do not divide `C`.
    pub fn try_init_with_snake(
        &self,
        activation: &SnakeActivationConfig,
        device: &Device,
    ) -> BunsenResult<DacResidualUnit> {
        let c = self.channels;
        Ok(DacResidualUnit {
            act1: snake(activation, c, device)?,
            conv1: causal_conv([c, c], self.kernel, self.dilation, self.groups, device)?,
            act2: snake(activation, c, device)?,
            conv2: causal_conv([c, c], self.pointwise_kernel, 1, 1, device)?,
        })
    }
}

/// The unit with DAC's activations, `SnakeBeta` in log scale; a
/// [`DacDecoder`] builds its units with its own
/// ([`try_init_with_snake`](DacResidualUnitConfig::try_init_with_snake)).
impl ModuleInit<DacResidualUnit> for DacResidualUnitConfig {
    /// # Errors
    /// As [`try_init_with_snake`](DacResidualUnitConfig::try_init_with_snake).
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<DacResidualUnit> {
        self.try_init_with_snake(&dac_snake(), device)
    }
}

/// A residual unit: Snake, a dilated causal convolution (dense, or grouped),
/// Snake, a (pointwise) convolution, and the input added.
///
/// Built by [`DacResidualUnitConfig`].
#[derive(Module, Debug)]
pub struct DacResidualUnit {
    /// The first activation.
    pub act1: SnakeActivation,

    /// The dilated convolution.
    pub conv1: CausalConv1d,

    /// The second activation.
    pub act2: SnakeActivation,

    /// The pointwise convolution.
    pub conv2: CausalConv1d,
}

impl DacResidualUnitMeta for DacResidualUnit {
    fn channels(&self) -> usize {
        self.conv1.channels()[0]
    }

    fn dilation(&self) -> usize {
        self.conv1.dilation()
    }

    fn kernel(&self) -> usize {
        self.conv1.kernel_size()
    }

    fn groups(&self) -> usize {
        self.conv1.groups()
    }

    fn pointwise_kernel(&self) -> usize {
        self.conv2.kernel_size()
    }
}

impl DacResidualUnit {
    /// `[B, C, T]` to `[B, C, T]`.
    pub fn forward(
        &self,
        x: Tensor<3>,
    ) -> Tensor<3> {
        let h = self.conv1.forward(self.act1.forward(x.clone()));
        x + self.conv2.forward(self.act2.forward(h))
    }

    /// A stream through the unit, not yet started.
    pub fn new_stream_context(&self) -> DacResidualUnitStreamContext {
        DacResidualUnitStreamContext {
            conv1: self.conv1.new_stream_context(),
            conv2: self.conv2.new_stream_context(),
        }
    }

    /// The stream's next chunk; joined, the chunks' outputs are
    /// [`forward`](Self::forward)'s.
    ///
    /// # Arguments
    /// - `x`: `[B, C, T]`, `T ≥ 1`.
    ///
    /// # Returns
    /// `[B, C, T]`.
    pub fn forward_stream(
        &self,
        x: Tensor<3>,
        ctx: &mut DacResidualUnitStreamContext,
    ) -> Tensor<3> {
        let h = conv_stream(&self.conv1, self.act1.forward(x.clone()), &mut ctx.conv1);
        x + conv_stream(&self.conv2, self.act2.forward(h), &mut ctx.conv2)
    }
}

/// One stream through a [`DacResidualUnit`]: its convolutions' streams.
///
/// A `Module` over bare tensors (see [`CausalConvStreamContext`]): moved with
/// `to_device`, never recorded or visited.
#[derive(Module, Debug)]
pub struct DacResidualUnitStreamContext {
    /// The dilated convolution's.
    pub conv1: CausalConvStreamContext,

    /// The pointwise convolution's.
    pub conv2: CausalConvStreamContext,
}

/// Common meta for [`DacDecoderBlock`] and
/// [`DacDecoderBlockConfig`].
pub trait DacDecoderBlockMeta {
    /// The channels, `[C_in, C_out]`.
    fn channels(&self) -> [usize; 2];

    /// The factor, `r`: output frames per input frame.
    fn factor(&self) -> usize;

    /// The upsampler's taps.
    fn kernel(&self) -> usize;

    /// The residual units' dilations, in order.
    fn dilations(&self) -> Vec<usize>;

    /// Whether an affine per channel ([`DacChannelAffine`]) runs first.
    fn input_affine(&self) -> bool;
}

/// Config for [`DacDecoderBlock`]: its upsampler, and each residual
/// unit's config.
#[derive(Config, Debug)]
pub struct DacDecoderBlockConfig {
    /// The channels, `[C_in, C_out]`.
    pub channels: [usize; 2],

    /// The factor, `r`.
    pub factor: usize,

    /// The upsampler's taps; at least `r`.
    pub kernel: usize,

    /// The residual units, in order, each over `C_out`.
    pub residuals: Vec<DacResidualUnitConfig>,

    /// Whether an affine per channel over `C_in`
    /// ([`DacChannelAffine`]) runs before the block's activation. Off by
    /// default.
    #[config(default = false)]
    pub input_affine: bool,
}

impl DacDecoderBlockMeta for DacDecoderBlockConfig {
    fn channels(&self) -> [usize; 2] {
        self.channels
    }

    fn factor(&self) -> usize {
        self.factor
    }

    fn kernel(&self) -> usize {
        self.kernel
    }

    fn dilations(&self) -> Vec<usize> {
        self.residuals.iter().map(|u| u.dilation).collect()
    }

    fn input_affine(&self) -> bool {
        self.input_affine
    }
}

impl DacDecoderBlockConfig {
    /// The block, each activation `activation`'s, its residual units' too
    /// (`activation`'s own channels ignored): as a [`DacDecoder`] builds its
    /// blocks, with its [`snake`](DacDecoderConfig::snake).
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a residual
    /// unit not over `C_out`; as the convolutions' builds: a factor of 0, a
    /// kernel shorter than it, or a unit's groups not dividing its channels,
    /// is refused.
    pub fn try_init_with_snake(
        &self,
        activation: &SnakeActivationConfig,
        device: &Device,
    ) -> BunsenResult<DacDecoderBlock> {
        let [c_in, c_out] = self.channels;
        if let Some(unit) = self.residuals.iter().find(|u| u.channels != c_out) {
            return Err(ConstraintError::new(
                "DacDecoderBlockConfig",
                "residuals",
                Rule::Relation {
                    lhs: (
                        "a residual unit's channels".into(),
                        unit.channels.to_string(),
                    ),
                    op: "==",
                    rhs: ("the block's output channels".into(), c_out.to_string()),
                },
            )
            .into());
        }
        Ok(DacDecoderBlock {
            input_affine: if self.input_affine {
                Some(DacChannelAffineConfig::new(c_in).try_init(device)?)
            } else {
                None
            },
            act: snake(activation, c_in, device)?,
            upsample: CausalConvTranspose1dConfig::new([c_in, c_out], self.kernel)
                .with_stride(self.factor)
                .try_init(device)?,
            residuals: self
                .residuals
                .iter()
                .map(|u| u.try_init_with_snake(activation, device))
                .collect::<BunsenResult<_>>()?,
        })
    }
}

/// The block with DAC's activations, `SnakeBeta` in log scale; a
/// [`DacDecoder`] builds its blocks with its own
/// ([`try_init_with_snake`](DacDecoderBlockConfig::try_init_with_snake)).
impl ModuleInit<DacDecoderBlock> for DacDecoderBlockConfig {
    /// # Errors
    /// As [`try_init_with_snake`](DacDecoderBlockConfig::try_init_with_snake).
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<DacDecoderBlock> {
        self.try_init_with_snake(&dac_snake(), device)
    }
}

/// A decoder block: optionally an affine per channel, then Snake, a causal
/// transposed convolution upsampling by `r` and halving the width, then
/// residual units.
///
/// Built by [`DacDecoderBlockConfig`].
///
/// ## Discussion
///
/// DAC's upsampler has a kernel of `2 r`, and its residual units are of
/// dilation 1, 3 and 9. `VoxCPM`'s blocks add the
/// [`input_affine`](Self::input_affine).
#[derive(Module, Debug)]
pub struct DacDecoderBlock {
    /// The affine per channel before the activation; `None`, none.
    pub input_affine: Option<DacChannelAffine>,

    /// The activation before the upsampler.
    pub act: SnakeActivation,

    /// The upsampler.
    pub upsample: CausalConvTranspose1d,

    /// The residual units.
    pub residuals: Vec<DacResidualUnit>,
}

impl DacDecoderBlockMeta for DacDecoderBlock {
    fn channels(&self) -> [usize; 2] {
        self.upsample.channels()
    }

    fn factor(&self) -> usize {
        self.upsample.stride()
    }

    fn kernel(&self) -> usize {
        self.upsample.kernel_size()
    }

    fn dilations(&self) -> Vec<usize> {
        self.residuals.iter().map(|u| u.dilation()).collect()
    }

    fn input_affine(&self) -> bool {
        self.input_affine.is_some()
    }
}

impl DacDecoderBlock {
    /// The block's input through its [`input_affine`](Self::input_affine)
    /// and activation.
    fn activate(
        &self,
        x: Tensor<3>,
    ) -> Tensor<3> {
        let x = match &self.input_affine {
            Some(affine) => affine.forward(x),
            None => x,
        };
        self.act.forward(x)
    }

    /// `[B, C_in, T]` to `[B, C_out, r T]`.
    pub fn forward(
        &self,
        x: Tensor<3>,
    ) -> Tensor<3> {
        let x = self.upsample.forward(self.activate(x));
        self.residuals.iter().fold(x, |x, unit| unit.forward(x))
    }

    /// A stream through the block, not yet started.
    pub fn new_stream_context(&self) -> DacDecoderBlockStreamContext {
        DacDecoderBlockStreamContext {
            upsample: self.upsample.new_stream_context(),
            residuals: self
                .residuals
                .iter()
                .map(DacResidualUnit::new_stream_context)
                .collect(),
        }
    }

    /// The stream's next chunk; joined, the chunks' outputs are
    /// [`forward`](Self::forward)'s.
    ///
    /// # Arguments
    /// - `x`: `[B, C_in, T]`, `T ≥ 1`.
    ///
    /// # Returns
    /// `[B, C_out, T · factor]`.
    pub fn forward_stream(
        &self,
        x: Tensor<3>,
        ctx: &mut DacDecoderBlockStreamContext,
    ) -> Tensor<3> {
        let x = self
            .upsample
            .forward_stream(self.activate(x), &mut ctx.upsample);
        self.residuals
            .iter()
            .zip(&mut ctx.residuals)
            .fold(x, |x, (unit, ctx)| unit.forward_stream(x, ctx))
    }
}

/// One stream through a [`DacDecoderBlock`]: its upsampler's and its
/// residual units' streams (its affine and activation are pointwise in
/// time, and keep none).
///
/// A `Module` over bare tensors (see [`CausalConvStreamContext`]): moved with
/// `to_device`, never recorded or visited.
#[derive(Module, Debug)]
pub struct DacDecoderBlockStreamContext {
    /// The upsampler's.
    pub upsample: CausalConvTransposeStreamContext,

    /// Each residual unit's, in order.
    pub residuals: Vec<DacResidualUnitStreamContext>,
}

/// Common meta for [`DacDecoder`] and [`DacDecoderConfig`].
pub trait DacDecoderMeta {
    /// The latent width, `L`: its input's.
    fn latent_width(&self) -> usize;

    /// Its width, `V`: its first block's input.
    fn width(&self) -> usize;

    /// Each block's factor.
    fn factors(&self) -> Vec<usize>;

    /// Its last width, its output convolution's input: the last block's
    /// output, or `V` without blocks.
    fn out_width(&self) -> usize;

    /// The input convolution's taps.
    fn in_kernel(&self) -> usize;

    /// The input convolution's channel groups.
    fn in_groups(&self) -> usize;

    /// Whether the input is separable: the input convolution over the
    /// latents, `[L, L]`, then a pointwise convolution into the width,
    /// `[L, V]`.
    fn input_pointwise(&self) -> bool;

    /// The output convolution's taps.
    fn out_kernel(&self) -> usize;

    /// Whether the output is bounded by a `tanh`.
    fn output_tanh(&self) -> bool;

    /// Output samples per input frame: the blocks' factors, multiplied.
    fn factor(&self) -> usize {
        self.factors().iter().product()
    }
}

/// Config for [`DacDecoder`]: its convolutions, its activation, and each
/// block's config.
///
/// ## Discussion
///
/// The defaults are DAC's. `VoxCPM`'s vocoder (Caramel-2's) takes plain Snake
/// ([`snake`](Self::snake)), a separable input ([`in_groups`](Self::in_groups)
/// of `L`, [`input_pointwise`](Self::input_pointwise)), an
/// [`output_tanh`](Self::output_tanh), and in its blocks an
/// [`input_affine`](DacDecoderBlockConfig::input_affine) and depthwise
/// residual units ([`groups`](DacResidualUnitConfig::groups) of `C`).
#[derive(Config, Debug)]
pub struct DacDecoderConfig {
    /// The latent width, `L`.
    pub latent_width: usize,

    /// The width, `V`: the first block's input.
    pub width: usize,

    /// The blocks, in order, each reading the one before's output.
    pub blocks: Vec<DacDecoderBlockConfig>,

    /// The input convolution's taps.
    #[config(default = 7)]
    pub in_kernel: usize,

    /// The output convolution's taps.
    #[config(default = 7)]
    pub out_kernel: usize,

    /// Every activation, the blocks' and residual units' too; its channels
    /// are set per activation. `SnakeBeta` in log scale (DAC's) by default.
    #[config(default = "SnakeActivationConfig::snake_beta_log_scale(0)")]
    pub snake: SnakeActivationConfig,

    /// The input convolution's channel groups, dividing `L` and its output
    /// channels; 1 by default.
    #[config(default = 1)]
    pub in_groups: usize,

    /// Whether the input is separable: the input convolution `[L, L]`, then a
    /// pointwise convolution `[L, V]`. Off by default: the input convolution
    /// is `[L, V]`.
    #[config(default = false)]
    pub input_pointwise: bool,

    /// Whether the output is bounded by a `tanh`. Off by default.
    #[config(default = false)]
    pub output_tanh: bool,
}

impl DacDecoderMeta for DacDecoderConfig {
    fn latent_width(&self) -> usize {
        self.latent_width
    }

    fn width(&self) -> usize {
        self.width
    }

    fn factors(&self) -> Vec<usize> {
        self.blocks.iter().map(|b| b.factor).collect()
    }

    fn out_width(&self) -> usize {
        self.blocks.last().map_or(self.width, |b| b.channels[1])
    }

    fn in_kernel(&self) -> usize {
        self.in_kernel
    }

    fn in_groups(&self) -> usize {
        self.in_groups
    }

    fn input_pointwise(&self) -> bool {
        self.input_pointwise
    }

    fn out_kernel(&self) -> usize {
        self.out_kernel
    }

    fn output_tanh(&self) -> bool {
        self.output_tanh
    }
}

impl ModuleInit<DacDecoder> for DacDecoderConfig {
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a block that
    /// does not read what the one before it (or the input) writes, or input
    /// groups that do not divide the input convolution's channels; as the
    /// blocks' builds.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<DacDecoder> {
        let mut width = self.width;
        for (i, block) in self.blocks.iter().enumerate() {
            if block.channels[0] != width {
                return Err(ConstraintError::new(
                    "DacDecoderConfig",
                    "blocks",
                    Rule::Chain {
                        index: i,
                        out: format!("{width} channels"),
                        r#in: format!("{} channels", block.channels[0]),
                    },
                )
                .into());
            }
            width = block.channels[1];
        }
        let (l, v) = (self.latent_width, self.width);
        let (input, input_pointwise) = if self.input_pointwise {
            (
                causal_conv([l, l], self.in_kernel, 1, self.in_groups, device)?,
                Some(causal_conv([l, v], 1, 1, 1, device)?),
            )
        } else {
            (
                causal_conv([l, v], self.in_kernel, 1, self.in_groups, device)?,
                None,
            )
        };
        let out = self.out_width();
        Ok(DacDecoder {
            input,
            input_pointwise,
            blocks: self
                .blocks
                .iter()
                .map(|b| b.try_init_with_snake(&self.snake, device))
                .collect::<BunsenResult<_>>()?,
            output_act: snake(&self.snake, out, device)?,
            output: causal_conv([out, 1], self.out_kernel, 1, 1, device)?,
            output_tanh: self.output_tanh,
        })
    }
}

/// A vocoder's decoder: a causal convolution into its width (or, separable,
/// a grouped one over the latents then a pointwise one into the width), its
/// blocks, then Snake, a causal convolution to one channel, and optionally a
/// `tanh`.
///
/// Built by [`DacDecoderConfig`].
///
/// ## Discussion
///
/// This is DAC's decoder; with the config's options, `VoxCPM`'s vocoder (see
/// [`DacDecoderConfig`]).
#[derive(Module, Debug)]
pub struct DacDecoder {
    /// The input convolution: `[L, V]`, or `[L, L]` when
    /// [`input_pointwise`](Self::input_pointwise) follows it.
    pub input: CausalConv1d,

    /// The pointwise convolution into the width, `[L, V]`, one tap; `None`,
    /// none.
    pub input_pointwise: Option<CausalConv1d>,

    /// The blocks, each upsampling and (the release's) halving the width.
    pub blocks: Vec<DacDecoderBlock>,

    /// The activation before the output.
    pub output_act: SnakeActivation,

    /// To one channel.
    pub output: CausalConv1d,

    /// Whether the output is bounded by a `tanh`.
    pub output_tanh: bool,
}

impl DacDecoderMeta for DacDecoder {
    fn latent_width(&self) -> usize {
        self.input.channels()[0]
    }

    fn width(&self) -> usize {
        self.input_pointwise
            .as_ref()
            .unwrap_or(&self.input)
            .channels()[1]
    }

    fn factors(&self) -> Vec<usize> {
        self.blocks.iter().map(|b| b.factor()).collect()
    }

    fn out_width(&self) -> usize {
        self.output.channels()[0]
    }

    fn in_kernel(&self) -> usize {
        self.input.kernel_size()
    }

    fn in_groups(&self) -> usize {
        self.input.groups()
    }

    fn input_pointwise(&self) -> bool {
        self.input_pointwise.is_some()
    }

    fn out_kernel(&self) -> usize {
        self.output.kernel_size()
    }

    fn output_tanh(&self) -> bool {
        self.output_tanh
    }
}

impl DacDecoder {
    /// Latents into the width: the input convolution, then the
    /// [`input_pointwise`](Self::input_pointwise) one, if any.
    ///
    /// # Arguments
    /// - `z`: `[B, L, T]`, `L` the latent width.
    ///
    /// # Returns
    /// `[B, V, T]`, the first block's input.
    pub fn input_forward(
        &self,
        z: Tensor<3>,
    ) -> Tensor<3> {
        let y = self.input.forward(z);
        match &self.input_pointwise {
            Some(pointwise) => pointwise.forward(y),
            None => y,
        }
    }

    /// The output convolution's samples, bounded by a `tanh` under
    /// [`output_tanh`](Self::output_tanh).
    fn bound(
        &self,
        y: Tensor<3>,
    ) -> Tensor<3> {
        if self.output_tanh { y.tanh() } else { y }
    }

    /// Latents to a waveform, the whole input at once.
    ///
    /// # Arguments
    /// - `z`: `[B, L, T]`, `L` the latent width.
    ///
    /// # Returns
    /// `[B, 1, T · factor]`.
    pub fn forward(
        &self,
        z: Tensor<3>,
    ) -> Tensor<3> {
        let y = self
            .blocks
            .iter()
            .fold(self.input_forward(z), |y, block| block.forward(y));
        self.bound(self.output.forward(self.output_act.forward(y)))
    }

    /// A stream through the decoder, not yet started.
    pub fn new_stream_context(&self) -> DacDecoderStreamContext {
        DacDecoderStreamContext {
            input: self.input.new_stream_context(),
            input_pointwise: self
                .input_pointwise
                .as_ref()
                .map(CausalConv1d::new_stream_context),
            blocks: self
                .blocks
                .iter()
                .map(DacDecoderBlock::new_stream_context)
                .collect(),
            output: self.output.new_stream_context(),
        }
    }

    /// The stream's next chunk of latents, to its samples; joined, the
    /// chunks' outputs are [`forward`](Self::forward)'s. Every layer is a
    /// causal convolution of stride 1, an upsampler, or pointwise in time, so
    /// a chunk's samples are final at once, and a stream needs no finish.
    ///
    /// # Arguments
    /// - `z`: `[B, L, T]`, `T ≥ 1`.
    ///
    /// # Returns
    /// `[B, 1, T · factor]`.
    ///
    /// # Panics
    /// When `ctx` is not of this decoder's layers (one with an input
    /// pointwise convolution and one without).
    pub fn forward_stream(
        &self,
        z: Tensor<3>,
        ctx: &mut DacDecoderStreamContext,
    ) -> Tensor<3> {
        let y = conv_stream(&self.input, z, &mut ctx.input);
        let y = match (&self.input_pointwise, &mut ctx.input_pointwise) {
            (Some(pointwise), Some(ctx)) => conv_stream(pointwise, y, ctx),
            (None, None) => y,
            _ => panic!("a DAC decoder stream of another decoder's input"),
        };
        let y = self
            .blocks
            .iter()
            .zip(&mut ctx.blocks)
            .fold(y, |y, (block, ctx)| block.forward_stream(y, ctx));
        let y = conv_stream(&self.output, self.output_act.forward(y), &mut ctx.output);
        self.bound(y)
    }
}

/// One stream through a [`DacDecoder`]: each convolution's stream.
///
/// A `Module` over bare tensors (see [`CausalConvStreamContext`]): moved with
/// `to_device`, never recorded or visited.
#[derive(Module, Debug)]
pub struct DacDecoderStreamContext {
    /// The input convolution's.
    pub input: CausalConvStreamContext,

    /// The input pointwise convolution's, when the decoder has one (one tap:
    /// it keeps no history).
    pub input_pointwise: Option<CausalConvStreamContext>,

    /// Each block's, in order.
    pub blocks: Vec<DacDecoderBlockStreamContext>,

    /// The output convolution's.
    pub output: CausalConvStreamContext,
}

#[cfg(test)]
mod tests {
    use burn::{
        module::{
            Module,
            ModuleMapper,
        },
        tensor::{
            Distribution,
            Tolerance,
        },
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::activation::SnakeActivationMeta,
        burner::module::module_param_shapes,
        errors::testing::ErrorMatcher,
        support::testing::{
            assert_meta,
            assert_tensors_close,
            cpu_device,
            seeded_tensor,
        },
    };

    /// A small vocoder's config: two blocks (x2 and x3), two residual units
    /// each.
    fn small() -> DacDecoderConfig {
        let residuals = |c: usize| {
            [1, 3]
                .into_iter()
                .map(|d| DacResidualUnitConfig::new(c, d))
                .collect::<Vec<_>>()
        };
        DacDecoderConfig::new(
            3,
            8,
            alloc::vec![
                DacDecoderBlockConfig::new([8, 4], 2, 4, residuals(4)),
                DacDecoderBlockConfig::new([4, 2], 3, 6, residuals(2)),
            ],
        )
    }

    /// [`small`] with every option `VoxCPM`'s: plain Snake, a separable input,
    /// an affine per block, depthwise residual units, a `tanh`.
    fn small_voxcpm_shaped() -> DacDecoderConfig {
        let mut config = small()
            .with_snake(SnakeActivationConfig::new(0))
            .with_in_groups(3)
            .with_input_pointwise(true)
            .with_output_tanh(true);
        for block in &mut config.blocks {
            block.input_affine = true;
            for unit in &mut block.residuals {
                unit.groups = unit.channels;
            }
        }
        config
    }

    /// Every parameter of `module` drawn from a seeded normal, so that no
    /// option is at its identity.
    fn perturbed<M: Module>(
        module: M,
        device: &Device,
    ) -> M {
        struct Perturb<'a> {
            device: &'a Device,
            seed: u64,
        }

        impl ModuleMapper for Perturb<'_> {
            fn map_float<const D: usize>(
                &mut self,
                param: Param<Tensor<D>>,
            ) -> Param<Tensor<D>> {
                self.seed += 1;
                let (seed, device) = (self.seed, self.device);
                param.map(|t| {
                    let noise =
                        seeded_tensor(seed, t.dims(), Distribution::Normal(0.0, 0.3), device);
                    t + noise
                })
            }
        }

        module.map(&mut Perturb { device, seed: 0 })
    }

    /// The record paths of `module`, sorted.
    fn paths<M: Module>(module: &M) -> Vec<alloc::string::String> {
        let mut paths: Vec<_> = module_param_shapes(module)
            .into_iter()
            .map(|p| p.path)
            .collect();
        paths.sort();
        paths
    }

    /// The config and the decoder built from it answer the meta alike, by
    /// default and with every option set; so do a block and a unit.
    #[test]
    #[serial]
    fn test_meta() {
        let device = cpu_device();
        for config in [small(), small_voxcpm_shaped()] {
            let decoder = config.init(&device);
            assert_meta!([config, decoder] agree => latent_width, width, factors, out_width,
                in_kernel, in_groups, input_pointwise, out_kernel, output_tanh, factor);
            assert_meta!([config.blocks[1], decoder.blocks[1]] agree => channels, factor, kernel,
                dilations, input_affine);
            assert_meta!([config.blocks[0].residuals[1], decoder.blocks[0].residuals[1]] agree =>
                channels, dilation, kernel, groups, pointwise_kernel);
        }
    }

    /// The default decoder is DAC's, and its record paths are: no option's
    /// parameter is there, and every activation is `SnakeBeta` in log scale.
    #[test]
    #[serial]
    fn test_default_record_paths() {
        let device = cpu_device();
        let config = DacDecoderConfig::new(
            3,
            4,
            alloc::vec![DacDecoderBlockConfig::new(
                [4, 2],
                2,
                4,
                alloc::vec![DacResidualUnitConfig::new(2, 1)],
            )],
        );
        let decoder = config.init(&device);
        let unit = "blocks.0.residuals.0";
        let mut expected: Vec<alloc::string::String> = [
            "input.conv.weight",
            "input.conv.bias",
            "blocks.0.act.alpha",
            "blocks.0.act.beta",
            "blocks.0.upsample.conv.weight",
            "blocks.0.upsample.conv.bias",
            "output_act.alpha",
            "output_act.beta",
            "output.conv.weight",
            "output.conv.bias",
        ]
        .into_iter()
        .map(Into::into)
        .chain(
            [
                "act1.alpha",
                "act1.beta",
                "conv1.conv.weight",
                "conv1.conv.bias",
                "act2.alpha",
                "act2.beta",
                "conv2.conv.weight",
                "conv2.conv.bias",
            ]
            .into_iter()
            .map(|p| format!("{unit}.{p}")),
        )
        .collect();
        expected.sort();
        assert_eq!(paths(&decoder), expected);
        let unit = &decoder.blocks[0].residuals[0];
        for act in [
            &decoder.output_act,
            &decoder.blocks[0].act,
            &unit.act1,
            &unit.act2,
        ] {
            assert!(act.separate_magnitude() && act.log_scale());
        }
        assert_eq!(unit.conv1.conv.weight.dims(), [2, 2, 7]);
    }

    /// `[dac_opt_snake]`: the config's activation is every activation's,
    /// each over its own channels; its own channels are ignored.
    #[test]
    #[serial]
    fn test_snake_reaches_every_activation() {
        let device = cpu_device();
        let decoder = small()
            .with_snake(SnakeActivationConfig::new(99).with_epsilon(1e-6))
            .init(&device);
        let mut acts = alloc::vec![(&decoder.output_act, 2)];
        for (block, [c_in, c_out]) in decoder.blocks.iter().zip([[8, 4], [4, 2]]) {
            acts.push((&block.act, c_in));
            for unit in &block.residuals {
                acts.extend([(&unit.act1, c_out), (&unit.act2, c_out)]);
            }
        }
        assert_eq!(acts.len(), 11);
        for (act, channels) in acts {
            assert_meta!([act] => {
                channels: channels,
                separate_magnitude: false,
                log_scale: false,
                epsilon: 1e-6,
            });
        }
        assert!(!paths(&decoder).iter().any(|p| p.ends_with(".beta")));
    }

    /// `[dac_opt_depthwise_residual]`: a unit's groups reach its dilated
    /// convolution alone, and groups that do not divide its channels are
    /// refused.
    #[test]
    #[serial]
    fn test_residual_groups() {
        let device = cpu_device();
        let unit = DacResidualUnitConfig::new(4, 3)
            .with_groups(4)
            .init(&device);
        assert_eq!(unit.conv1.conv.weight.dims(), [4, 1, 7]);
        assert_eq!(unit.conv2.conv.weight.dims(), [4, 4, 1]);
        assert_eq!([unit.groups(), unit.conv2.groups()], [4, 1]);
        ErrorMatcher::constraint()
            .constraint_on("CausalConv1dConfig", "groups")
            .assert_err(
                &ModuleInit::<DacResidualUnit>::try_init(
                    &DacResidualUnitConfig::new(4, 3).with_groups(3),
                    &device,
                )
                .map(|_| ()),
            );
    }

    /// `[dac_opt_separable_input]`: the input convolution maps the latents
    /// onto themselves in its groups, the pointwise one into the width, and
    /// [`input_forward`](DacDecoder::input_forward) runs both; without the
    /// pointwise convolution it is the input convolution alone.
    #[test]
    #[serial]
    fn test_separable_input() {
        let device = cpu_device();
        let z = seeded_tensor(7, [2, 3, 5], Distribution::Normal(0.0, 1.0), &device);

        let decoder = perturbed(small_voxcpm_shaped().init(&device), &device);
        assert_eq!(decoder.input.conv.weight.dims(), [3, 1, 7]);
        let pointwise = decoder.input_pointwise.as_ref().expect("a pointwise conv");
        assert_eq!(pointwise.conv.weight.dims(), [8, 3, 1]);
        let y = decoder.input_forward(z.clone());
        assert_eq!(y.dims(), [2, 8, 5]);
        y.into_data().assert_eq(
            &pointwise
                .forward(decoder.input.forward(z.clone()))
                .into_data(),
            true,
        );

        let plain = small().with_in_groups(1).init(&device);
        assert!(plain.input_pointwise.is_none());
        plain
            .input_forward(z.clone())
            .into_data()
            .assert_eq(&plain.input.forward(z).into_data(), true);

        ErrorMatcher::constraint()
            .constraint_on("CausalConv1dConfig", "groups")
            .assert_err(
                &ModuleInit::<DacDecoder>::try_init(
                    &small().with_in_groups(2).with_input_pointwise(true),
                    &device,
                )
                .map(|_| ()),
            );
    }

    /// `[dac_opt_block_affine]`: a block's affine starts at the identity, and
    /// scales and shifts each input channel before the activation.
    #[test]
    #[serial]
    fn test_block_affine() {
        let device = cpu_device();
        let config = small().blocks[0].clone().with_input_affine(true);
        let identity = config.init(&device);
        let affine = identity.input_affine.as_ref().expect("an affine");
        assert_meta!([affine] => { channels: 8 });
        let x = seeded_tensor(3, [2, 8, 5], Distribution::Normal(0.0, 1.0), &device);
        affine
            .forward(x.clone())
            .into_data()
            .assert_eq(&x.clone().into_data(), true);

        let block = perturbed(identity, &device);
        let affine = block.input_affine.clone().expect("an affine");
        let (scale, bias) = (affine.scale.val(), affine.bias.val());
        let mut without = block.clone();
        without.input_affine = None;
        let by_hand = x.clone() * scale.reshape([1, 8, 1]) + bias.reshape([1, 8, 1]);
        assert_tensors_close(
            &block.forward(x),
            &without.forward(by_hand),
            Tolerance::rel_abs(1e-5, 1e-5),
        );
    }

    /// `[dac_opt_tanh]`: the output is the plain decoder's, through `tanh`.
    #[test]
    #[serial]
    fn test_output_tanh() {
        let device = cpu_device();
        let bounded = perturbed(small().with_output_tanh(true).init(&device), &device);
        let mut plain = bounded.clone();
        plain.output_tanh = false;
        let z = seeded_tensor(5, [1, 3, 4], Distribution::Normal(0.0, 1.0), &device);
        assert_tensors_close(
            &bounded.forward(z.clone()),
            &plain.forward(z).tanh(),
            Tolerance::rel_abs(1e-5, 1e-5),
        );
    }

    /// A stream's samples are the whole forward's, whatever the chunks of
    /// latents, by default and with every option set.
    #[test]
    #[serial]
    fn test_stream_matches_forward() {
        let device = cpu_device();
        for config in [small(), small_voxcpm_shaped()] {
            let decoder = perturbed(config.init(&device), &device);
            for t in [1, 4, 9] {
                let z = seeded_tensor(t as u64, [2, 3, t], Distribution::Normal(0.0, 1.0), &device);
                let whole = decoder.forward(z.clone());
                assert_eq!(whole.dims(), [2, 1, t * 6]);
                for size in [1, 2, 4, t] {
                    let mut ctx = decoder.new_stream_context();
                    let chunks: Vec<Tensor<3>> = (0..t)
                        .step_by(size)
                        .map(|at| {
                            let end = (at + size).min(t);
                            decoder.forward_stream(z.clone().slice(s![.., .., at..end]), &mut ctx)
                        })
                        .collect();
                    assert_tensors_close(
                        &Tensor::cat(chunks, 2),
                        &whole,
                        Tolerance::rel_abs(1e-4, 1e-4),
                    );
                }
            }
        }
    }

    /// A stream opened by a decoder without an input pointwise convolution
    /// is refused by one with it.
    #[test]
    #[serial]
    #[should_panic(expected = "a DAC decoder stream of another decoder's input")]
    fn test_stream_of_another_input() {
        let device = cpu_device();
        let separable = small().with_input_pointwise(true).init(&device);
        let mut ctx = small().init(&device).new_stream_context();
        let _ = separable.forward_stream(Tensor::zeros([1, 3, 2], &device), &mut ctx);
    }

    /// The `VoxCPM` toy vocoder (`validation/tools/gen_voxcpm_toy_fixtures.py`,
    /// `testdata/voxcpm/dac.safetensors`): latent width 8, width 16, blocks
    /// x3 (16 to 8, 6 taps) and x2 (8 to 4, 4 taps), residual units of
    /// dilation 1, 3, 9; every option `VoxCPM`'s. Every weight of the fixture
    /// loads, and none is left.
    #[cfg(feature = "store")]
    fn toy_voxcpm_vocoder(device: &Device) -> (DacDecoder, crate::support::testing::ToyFixture) {
        use crate::{
            data::formats::apply_named_tensors,
            support::testing::{
                ToyFixture,
                testdata,
            },
        };

        let block = |channels: [usize; 2], factor: usize| {
            let c = channels[1];
            DacDecoderBlockConfig::new(
                channels,
                factor,
                2 * factor,
                [1, 3, 9]
                    .into_iter()
                    .map(|d| DacResidualUnitConfig::new(c, d).with_groups(c))
                    .collect(),
            )
            .with_input_affine(true)
        };
        let config = DacDecoderConfig::new(8, 16, alloc::vec![block([16, 8], 3), block([8, 4], 2)])
            .with_snake(SnakeActivationConfig::new(0))
            .with_in_groups(8)
            .with_input_pointwise(true)
            .with_output_tanh(true);
        let mut fixture = ToyFixture::load(testdata!("voxcpm/dac.safetensors"), device);
        let mut decoder = config.init(device);
        let applied = apply_named_tensors(&mut decoder, fixture.take_weights(), |n| Some(n.into()))
            .expect("the toy vocoder's weights");
        assert_eq!(applied.applied.len(), 53, "{:?}", applied.applied);
        assert_eq!(module_param_shapes(&decoder).len(), 53);
        assert!(applied.unused.is_empty(), "{:?}", applied.unused);
        (decoder, fixture)
    }

    /// The `VoxCPM` toy vocoder decodes the latents as caramel.py's
    /// `CaramelVocoder.decode` does, whole.
    #[cfg(feature = "store")]
    #[test]
    #[serial]
    fn test_voxcpm_toy_vocoder() {
        let device = crate::support::testing::performance_device();
        let (decoder, fixture) = toy_voxcpm_vocoder(&device);
        fixture.assert_io("dac", "audio", decoder.forward(fixture.io("latents")));
    }

    /// The `VoxCPM` toy vocoder as a stream, in chunks of 1, 2 and 3 patches (2
    /// latents each): joined, each is the reference's stream (its own carried
    /// state) and the whole decode.
    #[cfg(feature = "store")]
    #[test]
    #[serial]
    fn test_voxcpm_toy_vocoder_stream() {
        use crate::support::testing::assert_io_close;

        let device = crate::support::testing::performance_device();
        let (decoder, fixture) = toy_voxcpm_vocoder(&device);
        let latents = fixture.io::<3>("latents");
        let t = latents.dims()[2];
        for patches in [1, 2, 3] {
            let size = 2 * patches;
            let mut ctx = decoder.new_stream_context();
            let chunks: Vec<Tensor<3>> = (0..t)
                .step_by(size)
                .map(|at| {
                    let end = (at + size).min(t);
                    decoder.forward_stream(latents.clone().slice(s![.., .., at..end]), &mut ctx)
                })
                .collect();
            let joined = Tensor::cat(chunks, 2);
            let key = format!("stream.{patches}");
            fixture.assert_io("dac", &key, joined.clone());
            assert_io_close(&format!("dac {key} vs whole"), joined, fixture.io("audio"));
        }
    }
}
