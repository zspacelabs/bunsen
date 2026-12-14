//! # Toy dense models, for tests
//!
//! [`toy_conv`] and [`toy_dense_structure`] build small, untrained dense
//! models whose shapes can be read by hand: a test adds only its heads. Behind
//! the `testing` feature, and not re-exported: name them by this module's
//! path.

use alloc::{
    vec,
    vec::Vec,
};

use burn::nn::BatchNormConfig;

use super::{
    DenseBackboneConfig,
    DenseHeadConfig,
    DensePredictionStructureConfig,
};
use crate::blocks::{
    activation::BunsenActivationConfig,
    conv::ConvBlock2dConfig,
    images::{
        models::{
            classifier_head::ClassifierHeadConfig,
            conv_net::ConvNetStructureConfig,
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
};

/// A sequence of one conv block: a bias-free `kernel x kernel` conv from
/// `channels[0]` to `channels[1]` at `stride`, padded `kernel / 2`
/// ([`ConvBlock2dConfig::padded`]), a batch norm and `SiLU`.
pub fn toy_conv(
    channels: [usize; 2],
    kernel: usize,
    stride: usize,
) -> MapSeq2dConfig {
    MapSeq2dConfig::convs(vec![
        ConvBlock2dConfig::padded(channels, kernel, stride)
            .with_norm(Some(BatchNormConfig::new(0).into()))
            .with_act(Some(BunsenActivationConfig::Silu))
            .match_norm_features(),
    ])
}

/// A toy dense model's structure over `heads`: a headless conv-net
/// backbone (a [`toy_conv`] stem to 4 channels at stride 2, then two stages
/// of one strided [`toy_conv`] each, to 8 and 16 channels), tapped at both
/// stages (strides 4 and 8), and one top-down fusion step (a nearest
/// upsample x2, the concatenation, a `1x1` [`toy_conv`] to 6). The heads read
/// two levels: 6 channels at stride 4, 16 at stride 8.
///
/// A structure draws nothing until `init`: seed the device first for the
/// same weights on every call.
pub fn toy_dense_structure(heads: Vec<DenseHeadConfig>) -> DensePredictionStructureConfig {
    DensePredictionStructureConfig::new(
        DenseBackboneConfig::ConvNet(ConvNetStructureConfig::new(
            toy_conv([3, 4], 3, 2),
            vec![toy_conv([4, 8], 3, 2), toy_conv([8, 16], 3, 2)],
            ClassifierHeadConfig::new(16, 0),
        )),
        vec![1, 2],
        PyramidFusionConfig::new(
            vec![8, 16],
            vec![PyramidPassConfig::new(
                PyramidDirection::TopDown,
                vec![PyramidStepConfig::new(
                    PyramidResampleConfig::nearest(2),
                    toy_conv([16 + 8, 6], 1, 1),
                )],
            )],
        ),
        heads,
    )
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;

    use super::*;
    use crate::blocks::{
        conv::ConvBlock2dMeta,
        images::{
            heads::{
                PyramidTowerHeadConfig,
                PyramidTowerSetConfig,
            },
            models::dense_prediction::DensePredictionMeta,
        },
        maps::MapStep2dConfig,
    };

    /// A toy conv keeps an odd kernel's size at stride 1 and halves it at
    /// stride 2.
    #[test]
    fn test_toy_conv_pads_half() {
        let MapStep2dConfig::Conv(block) = &toy_conv([3, 4], 3, 2).steps[0] else {
            panic!("a conv step");
        };
        assert_eq!(block.try_output_resolution([8, 10]).unwrap(), [4, 5]);
    }

    /// The toy structure's levels are 6 channels at stride 4 and 16 at
    /// stride 8.
    #[test]
    fn test_toy_dense_structure_levels() {
        let config =
            toy_dense_structure(vec![DenseHeadConfig::Towers(PyramidTowerHeadConfig::new(
                vec![6, 16],
                vec![PyramidTowerSetConfig::new(
                    "boxes".to_string(),
                    vec![toy_conv([6, 3], 1, 1), toy_conv([16, 3], 1, 1)],
                )],
            ))]);
        config.try_validate().unwrap();
        assert_eq!(config.try_level_strides().unwrap(), vec![[4, 4], [8, 8]]);
    }
}
