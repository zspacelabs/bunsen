//! Test support for the depth driver: a tiny depth model and its card, and a
//! tiny Video Depth Anything model and its card.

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
            patching::pos_embed_resample::PosEmbedResample,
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
    kits::images::{
        depth::depth_anything::{
            DepthAnythingContractConfig,
            DepthAnythingTemporalConfig,
        },
        support::{
            card::{
                DepthKind,
                ImageDepthCard,
                ImageModelCard,
            },
            transform::{
                ImageCropMode,
                ImageEvalTransformConfig,
                ImageFitRule,
                ImageInterpolation,
            },
            vit::ViTContractConfig,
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
                            .with_mode(InterpolateMode::Linear {
                                coordinate_transform:
                                    burn::tensor::ops::CoordinateTransformMode::AlignCorners,
                            }),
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

/// [`toy_depth_model`]'s card: a stretch to 32x32, metric depth in `depth`,
/// resized to the source bilinearly with aligned corners.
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
    .with_task(ImageDepthCard::new("depth", DepthKind::Metric))
}

/// A tiny untrained Video Depth Anything model, seeded: a 16-wide `DINOv2` of
/// five layers in 14x14 patches, reassembled to 8, 16, 32 and 32, fused at
/// 32, temporal over Video Depth Anything's 32 frames, relative depth.
/// Its weights are seeded: the same on every call.
pub fn toy_video_depth_model() -> DensePredictionModel {
    let device = cpu_device();
    device.seed(31);
    toy_video_depth_policy().init(&device)
}

/// [`toy_video_depth_model`]'s card: the frames fit to a multiple of 14, at
/// least 28 a side, by the unaliased cubic; relative inverse depth.
pub fn toy_video_depth_model_card() -> ImageModelCard {
    ImageModelCard::new(
        ImageEvalTransformConfig::new()
            .with_size([28, 28])
            .with_crop_pct(1.0)
            .with_crop_mode(ImageCropMode::FitMultiple {
                multiple: 14,
                rule: ImageFitRule::LowerBound,
            })
            .with_interpolation(ImageInterpolation::BicubicUnaliased),
    )
    .with_task(toy_video_depth_policy().depth_card())
}

/// [`toy_video_depth_model`]'s policy.
fn toy_video_depth_policy() -> DepthAnythingContractConfig {
    DepthAnythingContractConfig::new(
        ViTContractConfig::new(28, 14, 16, 5, 2, 0).with_layer_scale(true),
        vec![0, 1, 3, 4],
        vec![8, 16, 32, 32],
        32,
    )
    .with_pos_resample(PosEmbedResample::ScaleOffset { offset: 0.1 })
    .with_temporal(Some(DepthAnythingTemporalConfig::new()))
}
