//! Test support for the detection driver: a tiny detector and its card.

use alloc::{
    string::ToString,
    vec,
};

use burn::nn::{
    BatchNormConfig,
    PaddingConfig2d,
    conv::Conv2dConfig,
};

use crate::{
    blocks::{
        activation::BunsenActivationConfig,
        conv::ConvBlock2dConfig,
        images::{
            heads::{
                PyramidTowerHeadConfig,
                PyramidTowerSetConfig,
            },
            models::{
                classifier_head::ClassifierHeadConfig,
                conv_net::ConvNetStructureConfig,
                dense_prediction::{
                    DenseBackboneConfig,
                    DenseHeadConfig,
                    DensePredictionConfig,
                    DensePredictionModel,
                },
            },
            pyramid::{
                PyramidDirection,
                PyramidFusionConfig,
                PyramidPassConfig,
                PyramidResampleConfig,
                PyramidStepConfig,
            },
        },
        maps::MapSeq2dConfig,
    },
    burner::module::ModuleInit,
    kits::images::support::{
        card::{
            ImageDetectionCard,
            ImageDetectionMode,
            ImageModelCard,
        },
        labels::ImageLabelSet,
        transform::{
            ImageCropMode,
            ImageEvalTransformConfig,
            ImageInterpolation,
        },
    },
    ops::images::boxes::{
        BoxDecodeConfig,
        BoxDistanceEncoding,
        BoxSelectionConfig,
    },
    support::testing::cpu_device,
};

/// A `k x k` conv block at `stride`, padded `k / 2`, normed, `SiLU`.
fn conv(
    channels: [usize; 2],
    kernel: usize,
    stride: usize,
) -> MapSeq2dConfig {
    let pad = kernel / 2;
    MapSeq2dConfig::convs(vec![
        ConvBlock2dConfig::new(
            Conv2dConfig::new(channels, [kernel, kernel])
                .with_stride([stride, stride])
                .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
                .with_bias(false),
        )
        .with_norm(Some(BatchNormConfig::new(0).into()))
        .with_act(Some(BunsenActivationConfig::Silu))
        .match_norm_features(),
    ])
}

/// A tiny untrained detector: a conv-net backbone tapped at strides 4
/// and 8, one top-down fusion step, box towers to 2 bins a side (8
/// channels) and class towers to 3 classes, as sets `boxes` and
/// `classes`.
pub fn toy_detector() -> DensePredictionModel {
    let plain = |[r#in, out]: [usize; 2]| {
        MapSeq2dConfig::convs(vec![
            ConvBlock2dConfig::new(Conv2dConfig::new([r#in, out], [1, 1])).with_act(None),
        ])
    };
    DensePredictionConfig::new(
        DenseBackboneConfig::ConvNet(ConvNetStructureConfig::new(
            conv([3, 4], 3, 2),
            vec![conv([4, 8], 3, 2), conv([8, 16], 3, 2)],
            ClassifierHeadConfig::new(16, 0),
        )),
        vec![1, 2],
        PyramidFusionConfig::new(
            vec![8, 16],
            vec![PyramidPassConfig::new(
                PyramidDirection::TopDown,
                vec![PyramidStepConfig::new(
                    PyramidResampleConfig::Nearest(2),
                    conv([16 + 8, 6], 1, 1),
                )],
            )],
        ),
        vec![DenseHeadConfig::Towers(PyramidTowerHeadConfig::new(
            vec![6, 16],
            vec![
                PyramidTowerSetConfig::new(
                    "boxes".to_string(),
                    vec![plain([6, 8]), plain([16, 8])],
                ),
                PyramidTowerSetConfig::new(
                    "classes".to_string(),
                    vec![plain([6, 3]), plain([16, 3])],
                ),
            ],
        ))],
    )
    .init(&cpu_device())
}

/// [`toy_detector`]'s card: a letterbox to 32 padded to multiples of 8,
/// three labels (`cat`, `dog`, `bus`), 2-bin distances, and a confidence
/// threshold low enough to select from random weights.
pub fn toy_detector_card() -> ImageModelCard {
    ImageModelCard::new(
        ImageEvalTransformConfig::new()
            .with_size([32, 32])
            .with_crop_pct(1.0)
            .with_crop_mode(ImageCropMode::Letterbox)
            .with_interpolation(ImageInterpolation::BilinearUnaliased)
            .with_mean(vec![0.0; 3])
            .with_std(vec![1.0; 3])
            .with_pad_fill(Some(vec![114.0 / 255.0; 3]))
            .with_pad_multiple(Some(8)),
    )
    .with_labels(Some(
        ImageLabelSet::try_parse("cat\ndog\nbus\n", None).unwrap(),
    ))
    .with_detection(Some(ImageDetectionCard::single(ImageDetectionMode {
        name: "suppression".to_string(),
        box_set: "boxes".to_string(),
        class_set: "classes".to_string(),
        decode: BoxDecodeConfig::new(BoxDistanceEncoding::Binned(2)),
        selection: BoxSelectionConfig::new()
            .with_confidence(0.1)
            .with_overlap(0.3),
    })))
}
