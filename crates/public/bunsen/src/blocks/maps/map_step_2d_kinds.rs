//! `MapStep2dMeta` for each step kind's config and module.

use alloc::format;

use burn::nn::{
    PaddingConfig2d,
    pool::{
        AvgPool2d,
        AvgPool2dConfig,
        MaxPool2d,
        MaxPool2dConfig,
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
            attention::{
                ChannelAttention,
                ChannelAttentionConfig,
                SpatialSelfAttention,
                SpatialSelfAttentionConfig,
                SpatialSelfAttentionMeta,
                SqueezeExciteMeta,
            },
            mixers::{
                Res2Conv,
                Res2ConvConfig,
                SelectiveKernel,
                SelectiveKernelConfig,
                SplitAttn,
                SplitAttnConfig,
            },
        },
        maps::{
            ConstantPad2d,
            ConstantPad2dConfig,
            ConstantPad2dMeta,
            MapAggregate2d,
            MapAggregate2dConfig,
            MapAggregate2dMeta,
            MapDrop2d,
            MapDrop2dConfig,
            MapExpAffine2d,
            MapExpAffine2dConfig,
            MapExpAffine2dMeta,
            MapResidual2d,
            MapResidual2dConfig,
            MapResidual2dMeta,
            MapSeq2dMeta,
            MapStep2dMeta,
        },
    },
    errors::{
        BunsenResult,
        ConstraintError,
    },
    ops::conv::get_same_padding,
};

/// Implements [`MapStep2dMeta`] for each listed type from one set of
/// bodies, each written over `$s`, the step (`&Self`).
macro_rules! step_meta {
    (
        [$($ty:ty),+ $(,)?] |$s:ident| {
            in_channels: $in_channels:expr,
            out_channels_for($c:ident): $out_channels_for:expr,
            stride: $stride:expr,
            try_output_resolution($r:ident): $try_output_resolution:expr $(,)?
        }
    ) => {
        $(
            impl MapStep2dMeta for $ty {
                #[allow(unused_variables)]
                fn in_channels(&self) -> Option<usize> {
                    let $s = self;
                    $in_channels
                }

                #[allow(unused_variables)]
                fn out_channels_for(
                    &self,
                    $c: usize,
                ) -> usize {
                    let $s = self;
                    $out_channels_for
                }

                #[allow(unused_variables)]
                fn stride(&self) -> [usize; 2] {
                    let $s = self;
                    $stride
                }

                #[allow(unused_variables)]
                fn try_output_resolution(
                    &self,
                    $r: [usize; 2],
                ) -> BunsenResult<[usize; 2]> {
                    let $s = self;
                    $try_output_resolution
                }
            }
        )+
    };
}

/// One axis' pool output length: `size` padded by `before` and `after`,
/// windows of `kernel` taps `dilation` apart, `stride` apart; in ceil mode a
/// last partial window counts unless it starts in the end padding. `None` when
/// no window fits, or for a zero kernel or stride.
fn pool_output_length(
    size: usize,
    kernel: usize,
    stride: usize,
    [before, after]: [usize; 2],
    dilation: usize,
    ceil_mode: bool,
) -> Option<usize> {
    if stride == 0 {
        return None;
    }
    let span = dilation * kernel.checked_sub(1)? + 1;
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

/// A pool's output resolution; a zero kernel or stride refused.
fn pool_resolution(
    padding: &PaddingConfig2d,
    kernel: [usize; 2],
    stride: [usize; 2],
    dilation: [usize; 2],
    ceil_mode: bool,
    input_resolution: [usize; 2],
) -> BunsenResult<[usize; 2]> {
    if kernel.contains(&0) {
        return Err(ConstraintError::zero_or_empty("MapStep2d", "pool.kernel_size").into());
    }
    if stride.contains(&0) {
        return Err(ConstraintError::zero_or_empty("MapStep2d", "pool.strides").into());
    }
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
/// a `filt_size` window at the stride; a side under 2 or a zero stride
/// refused.
fn blur_resolution(
    blur: &impl BlurPool2dMeta,
    input_resolution: [usize; 2],
) -> BunsenResult<[usize; 2]> {
    if blur.filt_size() < 2 {
        return Err(ConstraintError::out_of_range(
            "MapStep2d",
            "blur.filt_size",
            blur.filt_size(),
            ">= 2",
        )
        .into());
    }
    if blur.stride() == 0 {
        return Err(ConstraintError::zero_or_empty("MapStep2d", "blur.stride").into());
    }
    let pad = blur.padding();
    let mut out = [0; 2];
    for d in 0..2 {
        out[d] = (input_resolution[d] > pad)
            .then(|| {
                pool_output_length(
                    input_resolution[d],
                    blur.filt_size(),
                    blur.stride(),
                    [pad, pad],
                    1,
                    false,
                )
            })
            .flatten()
            .ok_or_else(|| {
                ConstraintError::custom(
                    "MapStep2d",
                    "blur",
                    format!(
                        "a {input_resolution:?} input is too small for the blur's reflect \
                         padding of {pad} and side of {}",
                        blur.filt_size()
                    ),
                )
            })?;
    }
    Ok(out)
}

/// A norm-and-activation step's channels: its norm's features, or any for
/// the identity (which has none).
fn norm_act_channels(features: usize) -> Option<usize> {
    (features != 0).then_some(features)
}

step_meta!([ConvBlock2dConfig, ConvBlock2d, PreActConvConfig, PreActConv] |s| {
    in_channels: Some(ConvBlock2dMeta::in_channels(s)),
    out_channels_for(c): ConvBlock2dMeta::out_channels(s),
    stride: ConvBlock2dMeta::stride(s),
    try_output_resolution(r): ConvBlock2dMeta::try_output_resolution(s, r),
});

step_meta!([NormActConfig, NormAct] |s| {
    in_channels: norm_act_channels(s.norm.num_features()),
    out_channels_for(c): c,
    stride: [1, 1],
    try_output_resolution(r): Ok(r),
});

step_meta!([BunsenActivationConfig, BunsenActivation] |s| {
    in_channels: None,
    out_channels_for(c): c,
    stride: [1, 1],
    try_output_resolution(r): Ok(r),
});

step_meta!([MaxPool2dConfig] |s| {
    in_channels: None,
    out_channels_for(c): c,
    stride: s.strides,
    try_output_resolution(r): pool_resolution(
        &s.padding,
        s.kernel_size,
        s.strides,
        s.dilation,
        s.ceil_mode,
        r,
    ),
});

step_meta!([MaxPool2d] |s| {
    in_channels: None,
    out_channels_for(c): c,
    stride: s.stride,
    try_output_resolution(r): pool_resolution(
        &s.padding,
        s.kernel_size,
        s.stride,
        s.dilation,
        s.ceil_mode,
        r,
    ),
});

step_meta!([AvgPool2dConfig] |s| {
    in_channels: None,
    out_channels_for(c): c,
    stride: s.strides,
    try_output_resolution(r): pool_resolution(
        &s.padding,
        s.kernel_size,
        s.strides,
        [1, 1],
        s.ceil_mode,
        r,
    ),
});

step_meta!([AvgPool2d] |s| {
    in_channels: None,
    out_channels_for(c): c,
    stride: s.stride,
    try_output_resolution(r): pool_resolution(
        &s.padding,
        s.kernel_size,
        s.stride,
        [1, 1],
        s.ceil_mode,
        r,
    ),
});

step_meta!([ConstantPad2dConfig, ConstantPad2d] |s| {
    in_channels: None,
    out_channels_for(c): c,
    stride: [1, 1],
    try_output_resolution(r): Ok(ConstantPad2dMeta::output_resolution(s, r)),
});

step_meta!([BlurPool2dConfig, BlurPool2d] |s| {
    in_channels: None,
    out_channels_for(c): c,
    stride: [BlurPool2dMeta::stride(s); 2],
    try_output_resolution(r): blur_resolution(s, r),
});

step_meta!([MapDrop2dConfig, MapDrop2d] |s| {
    in_channels: MapSeq2dMeta::in_channels(&s.inner),
    out_channels_for(c): MapSeq2dMeta::out_channels_for(&s.inner, c),
    stride: MapSeq2dMeta::stride(&s.inner),
    try_output_resolution(r): MapSeq2dMeta::try_output_resolution(&s.inner, r),
});

step_meta!([ChannelAttentionConfig, ChannelAttention] |s| {
    in_channels: match s {
        Self::Se(se) => Some(SqueezeExciteMeta::channels(se)),
        Self::Eca(_) => None,
    },
    out_channels_for(c): c,
    stride: [1, 1],
    try_output_resolution(r): Ok(r),
});

step_meta!([SpatialSelfAttentionConfig, SpatialSelfAttention] |s| {
    in_channels: Some(SpatialSelfAttentionMeta::channels(s)),
    out_channels_for(c): c,
    stride: [1, 1],
    try_output_resolution(r): Ok(r),
});

step_meta!([Res2ConvConfig, Res2Conv] |s| {
    in_channels: Some(s.channels()),
    out_channels_for(c): s.channels(),
    stride: [s.stride(); 2],
    try_output_resolution(r): match s.convs.first() {
        Some(conv) => ConvBlock2dMeta::try_output_resolution(conv, r),
        None => Err(ConstraintError::zero_or_empty("Res2Conv", "convs").into()),
    },
});

step_meta!([SplitAttnConfig, SplitAttn] |s| {
    in_channels: Some(s.in_channels()),
    out_channels_for(c): s.out_channels(),
    stride: [s.stride(); 2],
    try_output_resolution(r): ConvBlock2dMeta::try_output_resolution(&s.conv, r),
});

step_meta!([SelectiveKernelConfig, SelectiveKernel] |s| {
    in_channels: Some(s.in_channels()),
    out_channels_for(c): s.out_channels(),
    stride: [s.stride(); 2],
    try_output_resolution(r): match s.paths.first() {
        Some(path) => ConvBlock2dMeta::try_output_resolution(path, r),
        None => Err(ConstraintError::zero_or_empty("SelectiveKernel", "paths").into()),
    },
});

step_meta!([MapResidual2dConfig, MapResidual2d] |s| {
    in_channels: MapResidual2dMeta::in_channels(s),
    out_channels_for(c): MapResidual2dMeta::out_channels_for(s, c),
    stride: MapResidual2dMeta::stride(s),
    try_output_resolution(r): MapResidual2dMeta::try_output_resolution(s, r),
});

step_meta!([MapAggregate2dConfig, MapAggregate2d] |s| {
    in_channels: Some(MapAggregate2dMeta::in_channels(s)),
    out_channels_for(c): MapAggregate2dMeta::out_channels(s),
    stride: MapAggregate2dMeta::stride(s),
    try_output_resolution(r): MapAggregate2dMeta::try_output_resolution(s, r),
});

step_meta!([MapExpAffine2dConfig, MapExpAffine2d] |s| {
    in_channels: Some(MapExpAffine2dMeta::channels(s)),
    out_channels_for(c): c,
    stride: [1, 1],
    try_output_resolution(r): Ok(r),
});
