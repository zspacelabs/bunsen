//! Test support for the depth driver: a tiny depth model and its card.

use alloc::{
    string::ToString,
    vec,
};

use burn::nn::{
    BatchNormConfig,
    PaddingConfig2d,
    conv::{
        Conv2dConfig,
        ConvTranspose2dConfig,
    },
    interpolate::{
        Interpolate2dConfig,
        InterpolateMode,
    },
};

use crate::{
    blocks::{
        activation::BunsenActivationConfig,
        conv::ConvBlock2dConfig,
        images::{
            heads::PyramidMapHeadConfig,
            models::{
                classifier_head::ClassifierHeadConfig,
                conv_net::ConvNetStructureConfig,
                dense_prediction::{
                    DenseBackboneConfig,
                    DenseHeadConfig,
                    DensePredictionModel,
                    DensePredictionStructureConfig,
                    FusedDenseHeadConfig,
                },
            },
            pyramid::{
                PyramidDirection,
                PyramidFusionConfig,
                PyramidMerge,
                PyramidPassConfig,
                PyramidResampleConfig,
                PyramidStepConfig,
            },
        },
        maps::{
            MapExpAffine2dConfig,
            MapSeq2dConfig,
            MapStep2dConfig,
        },
    },
    burner::module::ModuleInit,
    kits::images::support::{
        card::{
            ImageDepthCard,
            ImageModelCard,
        },
        transform::{
            ImageCropMode,
            ImageEvalTransformConfig,
            ImageInterpolation,
        },
    },
    support::testing::cpu_device,
};

/// A `k x k` conv block at `stride`, padded `k / 2`, normed, `SiLU`.
fn conv(
    channels: [usize; 2],
    kernel: usize,
    stride: usize,
) -> ConvBlock2dConfig {
    let pad = kernel / 2;
    ConvBlock2dConfig::new(
        Conv2dConfig::new(channels, [kernel, kernel])
            .with_stride([stride, stride])
            .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
            .with_bias(false),
    )
    .with_norm(Some(BatchNormConfig::new(0).into()))
    .with_act(Some(BunsenActivationConfig::Silu))
    .match_norm_features()
}

/// A tiny untrained depth model: a conv-net backbone tapped at strides 4 and
/// 8, one top-down fusion step, and a fused head: a feature pyramid network
/// of its own (`1x1` laterals to 4, a corner-aligned bilinear upsample, a sum,
/// a `3x3` refinement), then a map head of a `3x3` conv block, a transposed
/// conv x2, a biased `1x1` to one channel and `exp` of its clamp: the set
/// `depth`, at stride 2.
/// Its weights are seeded: the same on every call.
pub fn toy_depth_model() -> DensePredictionModel {
    let device = cpu_device();
    device.seed(23);
    let head_fusion = PyramidFusionConfig::new(
        vec![6, 16],
        vec![PyramidPassConfig::new(
            PyramidDirection::TopDown,
            vec![
                PyramidStepConfig::new(
                    PyramidResampleConfig::Interpolate(
                        Interpolate2dConfig::new()
                            .with_scale_factor(Some([2.0, 2.0]))
                            .with_mode(InterpolateMode::Linear)
                            .with_align_corners(true),
                    ),
                    MapSeq2dConfig::convs(vec![conv([4, 4], 3, 1)]),
                )
                .with_merge(PyramidMerge::Add),
            ],
        )],
    )
    .with_laterals(vec![
        MapSeq2dConfig::convs(vec![conv([6, 4], 1, 1)]),
        MapSeq2dConfig::convs(vec![conv([16, 4], 1, 1)]),
    ]);
    let mut post = MapSeq2dConfig::convs(vec![
        ConvBlock2dConfig::new(Conv2dConfig::new([4, 1], [1, 1])).with_act(None),
    ]);
    post.steps.push(MapStep2dConfig::ExpAffine(
        MapExpAffine2dConfig::new(1).with_clamp(Some([-4.0, 5.0])),
    ));
    DensePredictionStructureConfig::new(
        DenseBackboneConfig::ConvNet(ConvNetStructureConfig::new(
            MapSeq2dConfig::convs(vec![conv([3, 4], 3, 2)]),
            vec![
                MapSeq2dConfig::convs(vec![conv([4, 8], 3, 2)]),
                MapSeq2dConfig::convs(vec![conv([8, 16], 3, 2)]),
            ],
            ClassifierHeadConfig::new(16, 0),
        )),
        vec![1, 2],
        PyramidFusionConfig::new(
            vec![8, 16],
            vec![PyramidPassConfig::new(
                PyramidDirection::TopDown,
                vec![PyramidStepConfig::new(
                    PyramidResampleConfig::nearest(2),
                    MapSeq2dConfig::convs(vec![conv([16 + 8, 6], 1, 1)]),
                )],
            )],
        ),
        vec![DenseHeadConfig::Fused(FusedDenseHeadConfig::new(
            head_fusion,
            vec![DenseHeadConfig::Map(
                PyramidMapHeadConfig::new(
                    "depth".to_string(),
                    vec![4, 4],
                    vec![],
                    MapSeq2dConfig::convs(vec![conv([4, 4], 3, 1)]),
                )
                .with_upsample(Some(PyramidResampleConfig::Transposed(
                    ConvTranspose2dConfig::new([4, 4], [2, 2]).with_stride([2, 2]),
                )))
                .with_post(Some(post)),
            )],
        ))],
    )
    .init(&device)
}

/// [`toy_depth_model`]'s card: a stretch to 32x32, depth in `depth`, resized
/// to the source with aligned corners.
pub fn toy_depth_model_card() -> ImageModelCard {
    ImageModelCard::new(
        ImageEvalTransformConfig::new()
            .with_size([32, 32])
            .with_crop_pct(1.0)
            .with_crop_mode(ImageCropMode::Squash)
            .with_interpolation(ImageInterpolation::BilinearUnaliased)
            .with_mean(vec![0.0; 3])
            .with_std(vec![1.0; 3]),
    )
    .with_depth(Some(ImageDepthCard {
        depth_set: "depth".to_string(),
        align_corners: true,
    }))
}
