//! Test support for the detection driver: a tiny detector and its card.

use alloc::{
    string::ToString,
    vec,
};

use burn::{
    module::Param,
    nn::{
        BatchNormConfig,
        PaddingConfig2d,
        conv::{
            Conv2dConfig,
            ConvTranspose2dConfig,
        },
    },
    tensor::Distribution,
};

use crate::{
    blocks::{
        activation::BunsenActivationConfig,
        conv::ConvBlock2dConfig,
        images::{
            heads::{
                PyramidCollapseStepConfig,
                PyramidMapHeadConfig,
                PyramidTowerHeadConfig,
                PyramidTowerSetConfig,
            },
            models::{
                classifier_head::ClassifierHeadConfig,
                conv_net::ConvNetStructureConfig,
                dense_prediction::{
                    DenseBackboneConfig,
                    DenseHead,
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
        maps::{
            MapSeq2dConfig,
            MapStep2d,
        },
    },
    burner::module::ModuleInit,
    kits::images::support::{
        card::{
            DetectionMaskSets,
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
    support::testing::{
        cpu_device,
        seeded_tensor,
    },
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

/// A plain biased `1x1` conv.
fn plain([r#in, out]: [usize; 2]) -> MapSeq2dConfig {
    MapSeq2dConfig::convs(vec![
        ConvBlock2dConfig::new(Conv2dConfig::new([r#in, out], [1, 1])).with_act(None),
    ])
}

/// The toy detectors' structure; with `masks`, a coefficient set and a
/// prototype head too.
fn toy_structure(masks: bool) -> DensePredictionStructureConfig {
    let mut sets = vec![
        PyramidTowerSetConfig::new("boxes".to_string(), vec![plain([6, 8]), plain([16, 8])]),
        PyramidTowerSetConfig::new("classes".to_string(), vec![plain([6, 3]), plain([16, 3])]),
    ];
    let mut heads = vec![];
    if masks {
        sets.push(PyramidTowerSetConfig::new(
            "mask_coefficients".to_string(),
            vec![plain([6, 4]), plain([16, 4])],
        ));
        heads.push(DenseHeadConfig::Map(
            PyramidMapHeadConfig::new(
                "prototypes".to_string(),
                vec![6, 16],
                vec![PyramidCollapseStepConfig::new(
                    conv([16, 6], 1, 1),
                    PyramidResampleConfig::nearest(2),
                )],
                conv([6, 5], 3, 1),
            )
            .with_upsample(Some(PyramidResampleConfig::Transposed(
                ConvTranspose2dConfig::new([5, 5], [2, 2]).with_stride([2, 2]),
            )))
            .with_post(Some(plain([5, 4]))),
        ));
    }
    heads.insert(
        0,
        DenseHeadConfig::Towers(PyramidTowerHeadConfig::new(vec![6, 16], sets)),
    );
    DensePredictionStructureConfig::new(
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
                    PyramidResampleConfig::nearest(2),
                    conv([16 + 8, 6], 1, 1),
                )],
            )],
        ),
        heads,
    )
}

/// A tiny untrained detector: a conv-net backbone tapped at strides 4
/// and 8, one top-down fusion step, box towers to 2 bins a side (8
/// channels) and class towers to 3 classes, as sets `boxes` and
/// `classes`. Its weights are seeded: the same on every call.
pub fn toy_detector() -> DensePredictionModel {
    let device = cpu_device();
    device.seed(17);
    toy_structure(false).init(&device)
}

/// [`toy_detector`] segmenting: 4 mask coefficients per point (set
/// `mask_coefficients`), and 4 prototypes (set `prototypes`, a map head
/// merging both levels, at stride 2). Its weights are seeded; its prototype
/// head's last conv is drawn at unit scale, its bias zero, so the prototypes
/// change sign across the map as a trained model's do (at the init's scale,
/// every mask comes out empty).
pub fn toy_segmenter() -> DensePredictionModel {
    let device = cpu_device();
    device.seed(18);
    let mut model: DensePredictionModel = toy_structure(true).init(&device);
    let DenseHead::Map(head) = &mut model.heads[1] else {
        unreachable!("the toy's second head is its prototype map");
    };
    let MapStep2d::Conv(block) = &mut head.post.as_mut().expect("a post").steps[0] else {
        unreachable!("the prototype head's last step is a conv");
    };
    let shape = block.conv.weight.dims();
    block.conv.weight = Param::from_tensor(seeded_tensor::<4>(
        5,
        shape,
        Distribution::Normal(0.0, 1.0),
        &device,
    ));
    block.conv.bias = block
        .conv
        .bias
        .take()
        .map(|b| Param::from_tensor(b.val().zeros_like()));
    model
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
        masks: None,
    })))
}

/// [`toy_segmenter`]'s card: [`toy_detector_card`]'s, its mode making masks
/// from `mask_coefficients` and `prototypes`.
pub fn toy_segmenter_card() -> ImageModelCard {
    let mut card = toy_detector_card();
    card.detection.as_mut().unwrap().default_mode_mut().masks = Some(DetectionMaskSets {
        coefficients: "mask_coefficients".to_string(),
        prototypes: "prototypes".to_string(),
    });
    card
}
