//! Test support for the depth driver: a tiny depth model and its card.

use alloc::{
    string::ToString,
    vec,
};

use burn::nn::{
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
        conv::ConvBlock2dConfig,
        images::{
            heads::{
                PyramidMapHeadConfig,
                PyramidMapStageConfig,
            },
            models::dense_prediction::{
                DenseHeadConfig,
                DensePredictionModel,
                FusedDenseHeadConfig,
                testing::{
                    toy_conv,
                    toy_dense_structure,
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

/// A tiny untrained depth model: [`toy_dense_structure`] (a conv-net backbone
/// tapped at strides 4 and 8, one top-down fusion step) and a fused head: a
/// feature pyramid network of its own (`1x1` laterals to 4, a corner-aligned
/// bilinear upsample, a sum, a `3x3` refinement), then a map head of a `3x3`
/// conv block, a transposed conv x2, a biased `1x1` to one channel and `exp`
/// of its clamp: the set `depth`, at stride 2.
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
                    toy_conv([4, 4], 3, 1),
                )
                .with_merge(PyramidMerge::Add),
            ],
        )],
    )
    .with_laterals(vec![toy_conv([6, 4], 1, 1), toy_conv([16, 4], 1, 1)]);
    let mut post = MapSeq2dConfig::convs(vec![
        ConvBlock2dConfig::new(Conv2dConfig::new([4, 1], [1, 1])).with_act(None),
    ]);
    post.steps.push(MapStep2dConfig::ExpAffine(
        MapExpAffine2dConfig::new(1).with_clamp(Some([-4.0, 5.0])),
    ));
    toy_dense_structure(vec![DenseHeadConfig::Fused(FusedDenseHeadConfig::new(
        head_fusion,
        vec![DenseHeadConfig::Map(
            PyramidMapHeadConfig::new("depth".to_string(), vec![4, 4], vec![])
                .with_pre(Some(toy_conv([4, 4], 3, 1)))
                .with_stages(vec![PyramidMapStageConfig::new(
                    PyramidResampleConfig::Transposed(
                        ConvTranspose2dConfig::new([4, 4], [2, 2]).with_stride([2, 2]),
                    ),
                    post,
                )]),
        )],
    ))])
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
    .with_task(ImageDepthCard {
        depth_set: "depth".to_string(),
        align_corners: true,
    })
}
