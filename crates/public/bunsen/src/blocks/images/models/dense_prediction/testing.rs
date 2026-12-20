//! # Toy dense models, for tests
//!
//! [`toy_conv`] and [`toy_dense_structure`] build small, untrained dense
//! models whose shapes can be read by hand: a test adds only its heads.
//! [`toy_vision_encoder`] and [`toy_vision_encoder_dense_structure`] are the
//! same over a vision encoder backbone. Behind the `testing` feature, and not
//! re-exported: name them by this module's path.

use alloc::{
    vec,
    vec::Vec,
};

use burn::nn::BatchNormConfig;

use super::{
    DenseBackboneConfig,
    DenseHeadConfig,
    DensePredictionStructureConfig,
    VisionEncoderDenseBackboneConfig,
};
use crate::{
    blocks::{
        activation::BunsenActivationConfig,
        conv::ConvBlock2dConfig,
        images::{
            models::{
                classifier_head::ClassifierHeadConfig,
                conv_net::ConvNetStructureConfig,
            },
            patching::{
                patch_embed::PatchEmbedConfig,
                prefix_tokens::PrefixTokensConfig,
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
        mlp::BunsenMlpConfig,
        norm::{
            BunsenLayerNormConfig,
            BunsenNormalizationConfig,
        },
        transformers::{
            attention::csa::{
                AttentionMask,
                CausalSelfAttentionConfig,
            },
            decoders::{
                causal::CausalDecoderBlockConfig,
                stack::UniformStackConfig,
            },
            embedding::RotaryEmbeddingConfig,
            models::vision_encoder::VisionEncoderStructureConfig,
        },
    },
    burner::module::ToStructureConfig,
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

/// A toy headless vision encoder: 16x16 images in 4x4 patches (a 4x4 grid,
/// stride 4), 8 wide; a class token and one register token before the
/// patches; three pre-norm layers of two heads (biased attention, a `GELU`
/// MLP 4x wide), and a final layer norm; a class-token pool and no head
/// norm.
pub fn toy_vision_encoder() -> VisionEncoderStructureConfig {
    let d = 8;
    let norm =
        || BunsenNormalizationConfig::Layer(BunsenLayerNormConfig::new(d).with_epsilon(1e-6));
    let stack = UniformStackConfig::new(
        3,
        CausalDecoderBlockConfig::new(
            CausalSelfAttentionConfig::new(2, 2, d)
                .with_norm(None)
                .with_qkv_bias(true)
                .with_output_bias(true)
                .with_mask(AttentionMask::Bidirectional)
                .into(),
            BunsenMlpConfig::expansion(d, 4)
                .with_act(BunsenActivationConfig::Gelu)
                .with_bias(true)
                .into(),
        )
        .with_norm(norm()),
        norm(),
        RotaryEmbeddingConfig::unrotated(4),
    )
    .to_structure();
    VisionEncoderStructureConfig::new(
        PatchEmbedConfig::new([16, 16], 4, 3, d).into(),
        PrefixTokensConfig::new(d, 16).with_reg_tokens(1),
        stack.into(),
        ClassifierHeadConfig::new(d, 0),
    )
}

/// A toy dense model's structure over `heads`: a [`toy_vision_encoder`]
/// backbone, its taps through the final norm, tapped at layers 0 and 2 (8
/// channels each, both at stride 4), and one top-down fusion step (a `1x1`
/// [`toy_conv`] resample, which keeps the resolution, the concatenation, a
/// `1x1` [`toy_conv`] to 6). The heads read two levels: 6 channels and 8,
/// both at stride 4, on 16x16 images.
///
/// A structure draws nothing until `init`: seed the device first for the
/// same weights on every call.
pub fn toy_vision_encoder_dense_structure(
    heads: Vec<DenseHeadConfig>
) -> DensePredictionStructureConfig {
    DensePredictionStructureConfig::new(
        DenseBackboneConfig::VisionEncoder(VisionEncoderDenseBackboneConfig::new(
            toy_vision_encoder(),
            true,
        )),
        vec![0, 2],
        PyramidFusionConfig::new(
            vec![8, 8],
            vec![PyramidPassConfig::new(
                PyramidDirection::TopDown,
                vec![PyramidStepConfig::new(
                    PyramidResampleConfig::Steps(toy_conv([8, 8], 1, 1)),
                    toy_conv([8 + 8, 6], 1, 1),
                )],
            )],
        ),
        heads,
    )
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;

    use num_rational::Ratio;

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
        assert_eq!(
            config.try_level_strides().unwrap(),
            vec![[4, 4].map(Ratio::from), [8, 8].map(Ratio::from)]
        );
        assert_eq!(config.input_multiple(), [8, 8]);
    }
}
