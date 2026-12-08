//! `MapStep2d`: one step of a `MapSeq2d`.

use alloc::{
    format,
    vec::Vec,
};

use burn::{
    config::Config,
    module::Module,
    nn::{
        PaddingConfig2d,
        pool::{
            AvgPool2d,
            AvgPool2dConfig,
            MaxPool2d,
            MaxPool2dConfig,
        },
    },
    prelude::Tensor,
    tensor::{
        Device,
        module::{
            avg_pool2d,
            max_pool2d,
        },
        ops::{
            AvgPoolOptions,
            MaxPoolOptions,
        },
    },
};

use crate::{
    blocks::{
        activation::{
            BunsenActivation,
            BunsenActivationConfig,
        },
        conv::{
            ConvBlock2d,
            ConvBlock2dConfig,
            ConvBlock2dMeta,
            NormAct,
            NormActConfig,
            PreActConv,
            PreActConvConfig,
        },
        images::{
            anti_alias::{
                BlurPool2d,
                BlurPool2dConfig,
                BlurPool2dMeta,
            },
            drop::drop_block::{
                DropBlock2d,
                DropBlock2dConfig,
            },
        },
        maps::{
            ConstantPad2d,
            ConstantPad2dConfig,
        },
    },
    burner::module::ModuleInit,
    errors::{
        BunsenResult,
        ConstraintError,
    },
    ops::conv::{
        get_same_padding,
        pad_same,
    },
};

/// [`MapStep2d`] Meta: a step's channels and geometry.
///
/// Implemented by [`MapStep2dConfig`] and [`MapStep2d`];
/// [`MapSeq2dMeta`](super::MapSeq2dMeta) folds it through a sequence.
pub trait MapStep2dMeta {
    /// The input channels the step requires; `None` when it takes any (a
    /// pool, a pad, an activation).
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
    /// no legal output (a window that does not fit the padded input).
    fn try_output_resolution(
        &self,
        input_resolution: [usize; 2],
    ) -> BunsenResult<[usize; 2]>;
}

/// [`MapStep2d`] Config.
#[derive(Config, Debug)]
pub enum MapStep2dConfig {
    /// A conv, then a norm and an activation.
    Conv(ConvBlock2dConfig),

    /// A norm and an activation, then a conv.
    PreActConv(PreActConvConfig),

    /// A norm and an activation; its channels are the norm's features
    /// (any, for the identity).
    NormAct(NormActConfig),

    /// An activation.
    Act(BunsenActivationConfig),

    /// A max pool. SAME padding pads `-inf` as timm's `MaxPool2dSame` does,
    /// for `ceil(size / stride)` outputs.
    MaxPool(MaxPool2dConfig),

    /// An average pool. SAME padding pads zeros, which count, as timm's
    /// `AvgPool2dSame` does.
    AvgPool(AvgPool2dConfig),

    /// A constant pad.
    Pad(ConstantPad2dConfig),

    /// A binomial blur, then a stride.
    Blur(BlurPool2dConfig),

    /// A drop block (training only; the identity at a drop probability of
    /// 0).
    DropBlock(DropBlock2dConfig),
}

/// One axis' pool output length: `size` padded by `before` and `after`,
/// windows of `kernel` taps `dilation` apart, `stride` apart; in ceil mode a
/// last partial window counts unless it starts in the end padding (torch's
/// rule). `None` when no window fits.
fn pool_output_length(
    size: usize,
    kernel: usize,
    stride: usize,
    [before, after]: [usize; 2],
    dilation: usize,
    ceil_mode: bool,
) -> Option<usize> {
    let span = dilation * (kernel - 1) + 1;
    let free = (size + before + after).checked_sub(span)?;
    let out = if ceil_mode {
        free.div_ceil(stride) + 1
    } else {
        free / stride + 1
    };
    Some(if ceil_mode && (out - 1) * stride >= size + before {
        out - 1
    } else {
        out
    })
}

/// A pool's `[before, after]` padding on each axis, for an input
/// resolution.
fn pool_padding(
    padding: &PaddingConfig2d,
    kernel: [usize; 2],
    stride: [usize; 2],
    dilation: [usize; 2],
    input_resolution: [usize; 2],
) -> [[usize; 2]; 2] {
    match padding {
        PaddingConfig2d::Valid => [[0, 0]; 2],
        PaddingConfig2d::Explicit(top, left, bottom, right) => [[*top, *bottom], [*left, *right]],
        PaddingConfig2d::Same => core::array::from_fn(|d| {
            let total = get_same_padding(input_resolution[d], kernel[d], stride[d], dilation[d]);
            [total / 2, total - total / 2]
        }),
    }
}

/// A pool's output resolution.
fn pool_resolution(
    padding: &PaddingConfig2d,
    kernel: [usize; 2],
    stride: [usize; 2],
    dilation: [usize; 2],
    ceil_mode: bool,
    input_resolution: [usize; 2],
) -> BunsenResult<[usize; 2]> {
    let pads = pool_padding(padding, kernel, stride, dilation, input_resolution);
    let mut out = [0; 2];
    for d in 0..2 {
        out[d] = pool_output_length(
            input_resolution[d],
            kernel[d],
            stride[d],
            pads[d],
            dilation[d],
            ceil_mode,
        )
        .ok_or_else(|| {
            ConstraintError::custom(
                "MapStep2d",
                "pool",
                format!(
                    "a {kernel:?} pool window (dilation {dilation:?}) does not fit the padded \
                     {input_resolution:?} input"
                ),
            )
        })?;
    }
    Ok(out)
}

/// A blur's output resolution: the input reflect-padded on each side, then
/// a `filt_size` window at the stride.
fn blur_resolution(
    blur: &impl BlurPool2dMeta,
    input_resolution: [usize; 2],
) -> BunsenResult<[usize; 2]> {
    let pad = blur.padding();
    let mut out = [0; 2];
    for d in 0..2 {
        if input_resolution[d] <= pad {
            return Err(ConstraintError::custom(
                "MapStep2d",
                "blur",
                format!(
                    "a {input_resolution:?} input is too small for the blur's reflect padding of \
                     {pad}"
                ),
            )
            .into());
        }
        out[d] = pool_output_length(
            input_resolution[d],
            blur.filt_size(),
            blur.stride(),
            [pad, pad],
            1,
            false,
        )
        .expect("a reflect-padded blur window fits");
    }
    Ok(out)
}

/// A norm-and-activation step's channels: its norm's features, or any for
/// the identity (which has none).
fn norm_act_channels(features: usize) -> Option<usize> {
    (features != 0).then_some(features)
}

impl MapStep2dMeta for MapStep2dConfig {
    fn in_channels(&self) -> Option<usize> {
        match self {
            Self::Conv(c) => Some(ConvBlock2dMeta::in_channels(c)),
            Self::PreActConv(c) => Some(ConvBlock2dMeta::in_channels(c)),
            Self::NormAct(c) => norm_act_channels(c.norm.num_features()),
            Self::Act(_)
            | Self::MaxPool(_)
            | Self::AvgPool(_)
            | Self::Pad(_)
            | Self::Blur(_)
            | Self::DropBlock(_) => None,
        }
    }

    fn out_channels_for(
        &self,
        in_channels: usize,
    ) -> usize {
        match self {
            Self::Conv(c) => ConvBlock2dMeta::out_channels(c),
            Self::PreActConv(c) => ConvBlock2dMeta::out_channels(c),
            _ => in_channels,
        }
    }

    fn stride(&self) -> [usize; 2] {
        match self {
            Self::Conv(c) => ConvBlock2dMeta::stride(c),
            Self::PreActConv(c) => ConvBlock2dMeta::stride(c),
            Self::MaxPool(c) => c.strides,
            Self::AvgPool(c) => c.strides,
            Self::Blur(c) => [c.stride; 2],
            Self::NormAct(_) | Self::Act(_) | Self::Pad(_) | Self::DropBlock(_) => [1, 1],
        }
    }

    fn try_output_resolution(
        &self,
        input_resolution: [usize; 2],
    ) -> BunsenResult<[usize; 2]> {
        match self {
            Self::Conv(c) => ConvBlock2dMeta::try_output_resolution(c, input_resolution),
            Self::PreActConv(c) => ConvBlock2dMeta::try_output_resolution(c, input_resolution),
            Self::MaxPool(c) => pool_resolution(
                &c.padding,
                c.kernel_size,
                c.strides,
                c.dilation,
                c.ceil_mode,
                input_resolution,
            ),
            Self::AvgPool(c) => pool_resolution(
                &c.padding,
                c.kernel_size,
                c.strides,
                [1, 1],
                c.ceil_mode,
                input_resolution,
            ),
            Self::Pad(c) => Ok(c.init().output_resolution(input_resolution)),
            Self::Blur(c) => blur_resolution(c, input_resolution),
            Self::NormAct(_) | Self::Act(_) | Self::DropBlock(_) => Ok(input_resolution),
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
            Self::PreActConv(c) => MapStep2d::PreActConv(c.try_init(device)?),
            Self::NormAct(c) => MapStep2d::NormAct(c.try_init(c.norm.num_features(), device)?),
            Self::Act(c) => MapStep2d::Act(c.try_init(device)?),
            Self::MaxPool(c) => MapStep2d::MaxPool(c.init()),
            Self::AvgPool(c) => MapStep2d::AvgPool(c.init()),
            Self::Pad(c) => MapStep2d::Pad(c.init()),
            Self::Blur(c) => MapStep2d::Blur(c.try_init(device)?),
            Self::DropBlock(c) => MapStep2d::DropBlock(c.try_init(device)?),
        })
    }
}

/// One step of a [`MapSeq2d`](super::MapSeq2d): a conv block (norm after, or
/// before), a norm and activation, an activation, a pool, a pad, a blur, or a
/// drop block.
///
/// Built by [`MapStep2dConfig`].
/// Implements [`MapStep2dMeta`].
#[derive(Module, Debug)]
// A few per sequence: the variants' size gap costs nothing worth a box.
#[allow(clippy::large_enum_variant)]
pub enum MapStep2d {
    /// A conv, then a norm and an activation.
    Conv(ConvBlock2d),

    /// A norm and an activation, then a conv.
    PreActConv(PreActConv),

    /// A norm and an activation.
    NormAct(NormAct),

    /// An activation.
    Act(BunsenActivation),

    /// A max pool.
    MaxPool(MaxPool2d),

    /// An average pool.
    AvgPool(AvgPool2d),

    /// A constant pad.
    Pad(ConstantPad2d),

    /// A binomial blur, then a stride.
    Blur(BlurPool2d),

    /// A drop block.
    DropBlock(DropBlock2d),
}

impl MapStep2dMeta for MapStep2d {
    fn in_channels(&self) -> Option<usize> {
        match self {
            Self::Conv(b) => Some(ConvBlock2dMeta::in_channels(b)),
            Self::PreActConv(c) => Some(ConvBlock2dMeta::in_channels(c)),
            Self::NormAct(n) => norm_act_channels(n.norm.num_features()),
            Self::Act(_)
            | Self::MaxPool(_)
            | Self::AvgPool(_)
            | Self::Pad(_)
            | Self::Blur(_)
            | Self::DropBlock(_) => None,
        }
    }

    fn out_channels_for(
        &self,
        in_channels: usize,
    ) -> usize {
        match self {
            Self::Conv(b) => ConvBlock2dMeta::out_channels(b),
            Self::PreActConv(c) => ConvBlock2dMeta::out_channels(c),
            _ => in_channels,
        }
    }

    fn stride(&self) -> [usize; 2] {
        match self {
            Self::Conv(b) => ConvBlock2dMeta::stride(b),
            Self::PreActConv(c) => ConvBlock2dMeta::stride(c),
            Self::MaxPool(p) => p.stride,
            Self::AvgPool(p) => p.stride,
            Self::Blur(b) => [b.stride; 2],
            Self::NormAct(_) | Self::Act(_) | Self::Pad(_) | Self::DropBlock(_) => [1, 1],
        }
    }

    fn try_output_resolution(
        &self,
        input_resolution: [usize; 2],
    ) -> BunsenResult<[usize; 2]> {
        match self {
            Self::Conv(b) => ConvBlock2dMeta::try_output_resolution(b, input_resolution),
            Self::PreActConv(c) => ConvBlock2dMeta::try_output_resolution(c, input_resolution),
            Self::MaxPool(p) => pool_resolution(
                &p.padding,
                p.kernel_size,
                p.stride,
                p.dilation,
                p.ceil_mode,
                input_resolution,
            ),
            Self::AvgPool(p) => pool_resolution(
                &p.padding,
                p.kernel_size,
                p.stride,
                [1, 1],
                p.ceil_mode,
                input_resolution,
            ),
            Self::Pad(p) => Ok(p.output_resolution(input_resolution)),
            Self::Blur(b) => blur_resolution(b, input_resolution),
            Self::NormAct(_) | Self::Act(_) | Self::DropBlock(_) => Ok(input_resolution),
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
            Self::PreActConv(c) => c.forward(input),
            Self::NormAct(n) => n.forward(input),
            Self::Act(a) => a.forward(input),
            Self::MaxPool(p) if p.padding == PaddingConfig2d::Same => max_pool2d(
                pad_same(
                    input,
                    p.kernel_size,
                    p.stride,
                    p.dilation,
                    f32::NEG_INFINITY,
                ),
                MaxPoolOptions::new(p.kernel_size)
                    .with_stride(p.stride)
                    .with_dilation(p.dilation)
                    .with_ceil_mode(p.ceil_mode),
            ),
            Self::MaxPool(p) => p.forward(input),
            Self::AvgPool(p) if p.padding == PaddingConfig2d::Same => avg_pool2d(
                pad_same(input, p.kernel_size, p.stride, [1, 1], 0.0),
                AvgPoolOptions::new(p.kernel_size)
                    .with_stride(p.stride)
                    .with_count_include_pad(p.count_include_pad)
                    .with_ceil_mode(p.ceil_mode),
            ),
            Self::AvgPool(p) => p.forward(input),
            Self::Pad(p) => p.forward(input),
            Self::Blur(b) => b.forward(input),
            Self::DropBlock(d) => d.forward(input),
        }
    }
}

/// The steps' metas, for a sequence's fold.
pub(crate) fn step_metas<T: MapStep2dMeta>(steps: &[T]) -> Vec<&dyn MapStep2dMeta> {
    steps.iter().map(|s| s as &dyn MapStep2dMeta).collect()
}

#[cfg(test)]
mod tests {
    use burn::{
        nn::BatchNormConfig,
        tensor::Distribution,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            images::models::conv_net::{
                ConvStemPool,
                ConvStemPoolConfig,
                MaxBlurPoolConfig,
            },
            norm::BunsenNormalizationConfig,
        },
        ops::drop::DropBlockOptions,
        support::testing::{
            cpu_device,
            seeded_tensor,
        },
    };

    fn step(config: MapStep2dConfig) -> MapStep2d {
        config.init(&cpu_device())
    }

    /// The paddings the pool tests sweep: none, symmetric, asymmetric, SAME.
    fn paddings(kernel: usize) -> Vec<PaddingConfig2d> {
        let half = kernel / 2;
        alloc::vec![
            PaddingConfig2d::Valid,
            PaddingConfig2d::Explicit(half, half, half, half),
            PaddingConfig2d::Explicit(0, 0, half, half),
            PaddingConfig2d::Same,
        ]
    }

    /// A pool's predicted resolution is the forward's, for max and average
    /// pools across kernels, strides, paddings (SAME too), dilations, ceil
    /// mode and input sizes.
    #[test]
    #[serial]
    fn test_pool_geometry_matches_forward() {
        let device = cpu_device();
        for kernel in [2, 3] {
            for stride in [1, 2, 3] {
                for padding in paddings(kernel) {
                    for ceil_mode in [false, true] {
                        let max = |dilation| {
                            MapStep2dConfig::MaxPool(
                                MaxPool2dConfig::new([kernel, kernel])
                                    .with_strides([stride, stride])
                                    .with_padding(padding.clone())
                                    .with_dilation([dilation, dilation])
                                    .with_ceil_mode(ceil_mode),
                            )
                        };
                        let avg = |count_include_pad| {
                            MapStep2dConfig::AvgPool(
                                AvgPool2dConfig::new([kernel, kernel])
                                    .with_strides([stride, stride])
                                    .with_padding(padding.clone())
                                    .with_count_include_pad(count_include_pad)
                                    .with_ceil_mode(ceil_mode),
                            )
                        };
                        for config in [max(1), max(2), avg(true), avg(false)] {
                            let module = step(config.clone());
                            for size in [5, 6, 7, 8] {
                                let label = format!("{config:?} on {size}");
                                let predicted = config.try_output_resolution([size, size + 1]).ok();
                                assert_eq!(
                                    predicted,
                                    module.try_output_resolution([size, size + 1]).ok(),
                                    "{label}"
                                );
                                let Some(predicted) = predicted else {
                                    continue;
                                };
                                let x = seeded_tensor::<4>(
                                    3,
                                    [1, 2, size, size + 1],
                                    Distribution::Default,
                                    &device,
                                );
                                let [_, _, h, w] = module.forward(x).dims();
                                assert_eq!([h, w], predicted, "{label}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// A window that does not fit the padded input is refused.
    #[test]
    fn test_pool_too_small() {
        let pool = MapStep2dConfig::MaxPool(MaxPool2dConfig::new([5, 5]));
        crate::errors::testing::ErrorMatcher::illegal()
            .assert_err(&pool.try_output_resolution([4, 9]));
    }

    /// The SAME max pool, the zero pad before a max pool, and the max pool
    /// before a blur are the stem pools they stand for, value for value.
    #[test]
    #[serial]
    fn test_steps_match_stem_pools() {
        let device = cpu_device();
        let pool3 = || MaxPool2dConfig::new([3, 3]).with_strides([2, 2]);
        let cases: [(ConvStemPoolConfig, Vec<MapStep2dConfig>); 3] = [
            (
                ConvStemPoolConfig::SameMax(pool3()),
                alloc::vec![MapStep2dConfig::MaxPool(
                    pool3().with_padding(PaddingConfig2d::Same)
                )],
            ),
            (
                ConvStemPoolConfig::ZeroPadMax(pool3()),
                alloc::vec![
                    MapStep2dConfig::Pad(ConstantPad2dConfig::uniform(1, 0.0)),
                    MapStep2dConfig::MaxPool(pool3()),
                ],
            ),
            (
                ConvStemPoolConfig::MaxBlur(MaxBlurPoolConfig::new(
                    MaxPool2dConfig::new([3, 3])
                        .with_strides([1, 1])
                        .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1)),
                    BlurPool2dConfig::new(),
                )),
                alloc::vec![
                    MapStep2dConfig::MaxPool(
                        MaxPool2dConfig::new([3, 3])
                            .with_strides([1, 1])
                            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1)),
                    ),
                    MapStep2dConfig::Blur(BlurPool2dConfig::new()),
                ],
            ),
        ];
        for (stem, steps) in cases {
            let stem: ConvStemPool = stem.init(&device);
            let steps: Vec<MapStep2d> = steps.iter().map(|c| c.init(&device)).collect();
            for size in [7, 8] {
                let x = seeded_tensor::<4>(5, [2, 3, size, size], Distribution::Default, &device);
                let expected = stem.forward(x.clone());
                let mut resolution = [size, size];
                let actual = steps.iter().fold(x, |x, s| {
                    resolution = s.try_output_resolution(resolution).unwrap();
                    s.forward(x)
                });
                assert_eq!(expected.dims()[2..], resolution, "{stem:?}");
                actual.into_data().assert_eq(&expected.into_data(), true);
            }
        }
    }

    /// A SAME average pool counts its zero padding, as timm's does: a map of
    /// ones averages below one at the padded edge.
    #[test]
    #[serial]
    fn test_same_avg_counts_its_zeros() {
        let device = cpu_device();
        let pool = step(MapStep2dConfig::AvgPool(
            AvgPool2dConfig::new([2, 2])
                .with_padding(PaddingConfig2d::Same)
                .with_count_include_pad(false),
        ));
        let y = pool.forward(Tensor::ones([1, 1, 3, 3], &device));
        assert_eq!(y.dims(), [1, 1, 2, 2]);
        let values = y.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(values, [1.0, 0.5, 0.5, 0.25]);
    }

    /// A norm-and-activation step takes its norm's channels (any for the
    /// identity); activations, pools, pads, blurs and drop blocks take any
    /// and pass them through; a pre-activation conv maps its conv's.
    #[test]
    #[serial]
    fn test_channels() {
        let norm_act = MapStep2dConfig::NormAct(NormActConfig::new(BatchNormConfig::new(6).into()));
        assert_eq!(norm_act.in_channels(), Some(6));
        assert_eq!(step(norm_act).in_channels(), Some(6));
        let identity =
            MapStep2dConfig::NormAct(NormActConfig::new(BunsenNormalizationConfig::Identity));
        assert_eq!(identity.in_channels(), None);
        let preact = MapStep2dConfig::PreActConv(
            PreActConvConfig::new(burn::nn::conv::Conv2dConfig::new([4, 8], [3, 3]))
                .with_norm(Some(BatchNormConfig::new(0).into())),
        );
        assert_eq!(preact.in_channels(), Some(4));
        assert_eq!(preact.out_channels_for(4), 8);
        assert_eq!(preact.try_output_resolution([5, 5]).unwrap(), [3, 3]);
        for any in [
            MapStep2dConfig::Act(BunsenActivationConfig::Relu),
            MapStep2dConfig::Pad(ConstantPad2dConfig::uniform(1, 0.0)),
            MapStep2dConfig::Blur(BlurPool2dConfig::new()),
            MapStep2dConfig::DropBlock(DropBlock2dConfig::new()),
        ] {
            assert_eq!(any.in_channels(), None);
            assert_eq!(any.out_channels_for(5), 5);
        }
        assert_eq!(
            MapStep2dConfig::Blur(BlurPool2dConfig::new())
                .try_output_resolution([7, 8])
                .unwrap(),
            [4, 4]
        );
    }

    /// A drop block at probability 0 is the identity, even while training.
    #[test]
    #[serial]
    fn test_drop_block_at_zero_is_identity() {
        let device = cpu_device().autodiff();
        let drop = MapStep2dConfig::DropBlock(DropBlock2dConfig::from(DropBlockOptions {
            drop_prob: 0.0,
            ..DropBlockOptions::default()
        }))
        .init(&device);
        let x = seeded_tensor::<4>(9, [1, 2, 8, 8], Distribution::Default, &device);
        drop.forward(x.clone())
            .into_data()
            .assert_eq(&x.into_data(), true);
    }
}
