//! Test support for the segmentation driver: a tiny semantic segmenter and
//! its card.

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
            heads::PyramidMapHeadConfig,
            models::{
                classifier_head::ClassifierHeadConfig,
                conv_net::ConvNetStructureConfig,
                dense_prediction::{
                    DenseBackboneConfig,
                    DenseHeadConfig,
                    DensePredictionModel,
                    DensePredictionStructureConfig,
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
            ImageModelCard,
            ImageSegmentationCard,
        },
        labels::ImageLabelSet,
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

/// A tiny untrained semantic segmenter: a conv-net backbone tapped at strides
/// 4 and 8, one top-down fusion step, and a map head on the finer level (a
/// `3x3` conv block, a biased `1x1` conv) to 3 classes' logits, the set
/// `classes`, at stride 4. Its weights are seeded: the same on every call.
pub fn toy_class_segmenter() -> DensePredictionModel {
    let device = cpu_device();
    device.seed(19);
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
        vec![DenseHeadConfig::Map(PyramidMapHeadConfig::new(
            "classes".to_string(),
            vec![6, 16],
            vec![],
            MapSeq2dConfig::convs(vec![
                conv([6, 6], 3, 1),
                ConvBlock2dConfig::new(Conv2dConfig::new([6, 3], [1, 1])).with_act(None),
            ]),
        ))],
    )
    .init(&device)
}

/// [`toy_class_segmenter`]'s card: a letterbox to 32 padded to multiples of
/// 8, three labels (`road`, `tree`, `sky`), class logits in `classes`.
pub fn toy_class_segmenter_card() -> ImageModelCard {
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
        ImageLabelSet::try_parse("road\ntree\nsky\n", None).unwrap(),
    ))
    .with_segmentation(Some(ImageSegmentationCard {
        class_set: "classes".to_string(),
    }))
}
