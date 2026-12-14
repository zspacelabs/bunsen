//! Test support for the segmentation driver: a tiny semantic segmenter and
//! its card.

use alloc::{
    string::ToString,
    vec,
};

use burn::nn::conv::Conv2dConfig;

use crate::{
    blocks::{
        conv::ConvBlock2dConfig,
        images::{
            heads::PyramidMapHeadConfig,
            models::dense_prediction::{
                DenseHeadConfig,
                DensePredictionModel,
                testing::{
                    toy_conv,
                    toy_dense_structure,
                },
            },
        },
        maps::MapStep2dConfig,
    },
    burner::module::ModuleInit,
    kits::images::support::{
        card::{
            ImageModelCard,
            ImageSegmentationCard,
        },
        labels::ImageLabelSet,
        testing::toy_letterbox_transform,
    },
    support::testing::cpu_device,
};

/// A tiny untrained semantic segmenter: [`toy_dense_structure`] (a conv-net
/// backbone tapped at strides 4 and 8, one top-down fusion step) and a map
/// head on the finer level (a `3x3` conv block, a biased `1x1` conv) to 3
/// classes' logits, the set `classes`, at stride 4. Its weights are seeded: the
/// same on every call.
pub fn toy_class_segmenter() -> DensePredictionModel {
    let device = cpu_device();
    device.seed(19);
    let mut pre = toy_conv([6, 6], 3, 1);
    pre.steps.push(MapStep2dConfig::Conv(
        ConvBlock2dConfig::new(Conv2dConfig::new([6, 3], [1, 1])).with_act(None),
    ));
    toy_dense_structure(vec![DenseHeadConfig::Map(PyramidMapHeadConfig::new(
        "classes".to_string(),
        vec![6, 16],
        vec![],
        pre,
    ))])
    .init(&device)
}

/// [`toy_class_segmenter`]'s card: a letterbox to 32 padded to multiples of
/// 8, three labels (`road`, `tree`, `sky`), class logits in `classes`.
pub fn toy_class_segmenter_card() -> ImageModelCard {
    ImageModelCard::new(toy_letterbox_transform())
        .with_labels(Some(
            ImageLabelSet::try_parse("road\ntree\nsky\n", None).unwrap(),
        ))
        .with_task(ImageSegmentationCard {
            class_set: "classes".to_string(),
        })
}
