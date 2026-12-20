//! `MapStep2dMeta` for each step kind's config and module.

use burn::nn::pool::{
    AvgPool2d,
    AvgPool2dConfig,
    MaxPool2d,
    MaxPool2dConfig,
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
                FrameSelfAttention,
                FrameSelfAttentionConfig,
                FrameSelfAttentionMeta,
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
            MapScale2d,
            MapScale2dConfig,
            MapSeq2dMeta,
            MapStep2dMeta,
        },
    },
    errors::{
        BunsenResult,
        ConstraintError,
    },
    ops::conv::try_pool_output_resolution,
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
    try_output_resolution(r): try_pool_output_resolution(
        r,
        s.kernel_size,
        s.strides,
        &s.padding,
        s.dilation,
        s.ceil_mode,
    ),
});

step_meta!([MaxPool2d] |s| {
    in_channels: None,
    out_channels_for(c): c,
    stride: s.stride,
    try_output_resolution(r): try_pool_output_resolution(
        r,
        s.kernel_size,
        s.stride,
        &s.padding,
        s.dilation,
        s.ceil_mode,
    ),
});

step_meta!([AvgPool2dConfig] |s| {
    in_channels: None,
    out_channels_for(c): c,
    stride: s.strides,
    try_output_resolution(r): try_pool_output_resolution(
        r,
        s.kernel_size,
        s.strides,
        &s.padding,
        [1, 1],
        s.ceil_mode,
    ),
});

step_meta!([AvgPool2d] |s| {
    in_channels: None,
    out_channels_for(c): c,
    stride: s.stride,
    try_output_resolution(r): try_pool_output_resolution(
        r,
        s.kernel_size,
        s.stride,
        &s.padding,
        [1, 1],
        s.ceil_mode,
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
    try_output_resolution(r): BlurPool2dMeta::try_output_resolution(s, r),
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

step_meta!([FrameSelfAttentionConfig, FrameSelfAttention] |s| {
    in_channels: Some(FrameSelfAttentionMeta::channels(s)),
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

step_meta!([MapScale2dConfig, MapScale2d] |s| {
    in_channels: None,
    out_channels_for(c): c,
    stride: [1, 1],
    try_output_resolution(r): Ok(r),
});
