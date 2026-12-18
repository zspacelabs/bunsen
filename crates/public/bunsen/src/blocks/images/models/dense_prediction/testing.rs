//! # Toy dense models, for tests
//!
//! [`toy_conv`] and [`toy_dense_structure`] build small, untrained dense
//! models whose shapes can be read by hand: a test adds only its heads.
//! [`toy_vision_encoder`] and [`toy_vision_encoder_dense_structure`] are the
//! same over a vision encoder backbone. [`toy_plain_conv`],
//! [`toy_reassemble`], [`toy_patch14_vision_encoder`] and
//! [`toy_reassemble_dense_structure`] build one whose levels come from a
//! reassemble of one stride's maps (DPT's shape). Behind the `testing`
//! feature, and not re-exported: name them by this module's path.

use alloc::{
    vec,
    vec::Vec,
};

use burn::nn::{
    BatchNormConfig,
    conv::ConvTranspose2dConfig,
    interpolate::InterpolateMode,
};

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
                PyramidReassembleConfig,
                PyramidReassembleLevelConfig,
                PyramidResampleConfig,
                PyramidResizeConfig,
                PyramidResizeTarget,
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
    toy_vision_encoder_of(16, 4, 3)
}

/// A toy headless vision encoder of four layers on 42x42 images in 14x14
/// patches (a 3x3 grid, stride 14): [`toy_vision_encoder`] but for its
/// image, patch and layer count.
pub fn toy_patch14_vision_encoder() -> VisionEncoderStructureConfig {
    toy_vision_encoder_of(42, 14, 4)
}

/// [`toy_vision_encoder`]'s layout on `image x image` images in `patch x
/// patch` patches, `layers` deep.
fn toy_vision_encoder_of(
    image: usize,
    patch: usize,
    layers: usize,
) -> VisionEncoderStructureConfig {
    let d = 8;
    let norm =
        || BunsenNormalizationConfig::Layer(BunsenLayerNormConfig::new(d).with_epsilon(1e-6));
    let stack = UniformStackConfig::new(
        layers,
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
    let grid = image / patch;
    VisionEncoderStructureConfig::new(
        PatchEmbedConfig::new([image, image], patch, 3, d).into(),
        PrefixTokensConfig::new(d, grid * grid).with_reg_tokens(1),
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

/// A sequence of one plain conv: a biased `kernel x kernel` conv from
/// `channels[0]` to `channels[1]` at `stride`, padded `kernel / 2`
/// ([`ConvBlock2dConfig::padded`]), no norm and no activation.
pub fn toy_plain_conv(
    channels: [usize; 2],
    kernel: usize,
    stride: usize,
) -> MapSeq2dConfig {
    let block = ConvBlock2dConfig::padded(channels, kernel, stride);
    let conv = block.conv.clone().with_bias(true);
    MapSeq2dConfig::convs(vec![ConvBlock2dConfig { conv, ..block }])
}

/// A toy reassemble of four maps of `in_channels` channels, all at one
/// stride, into levels of 4, 5, 6 and 7 channels at a quarter, a half, one
/// and two times that stride: each map a `1x1` [`toy_plain_conv`]
/// projection, then a x4 transposed conv (kernel 4, stride 4), a x2 one,
/// none, and a `3x3` stride-2 [`toy_plain_conv`] (padded 1: an odd side `n`
/// becomes `(n + 1) / 2`).
pub fn toy_reassemble(in_channels: usize) -> PyramidReassembleConfig {
    let transposed = |c: usize, k: usize| {
        PyramidResampleConfig::Transposed(
            ConvTranspose2dConfig::new([c, c], [k, k]).with_stride([k, k]),
        )
    };
    let level = |c: usize, resample: Option<PyramidResampleConfig>| {
        PyramidReassembleLevelConfig::new(toy_plain_conv([in_channels, c], 1, 1))
            .with_resample(resample)
    };
    PyramidReassembleConfig::new(
        vec![in_channels; 4],
        vec![
            level(4, Some(transposed(4, 4))),
            level(5, Some(transposed(5, 2))),
            level(6, None),
            level(
                7,
                Some(PyramidResampleConfig::Steps(toy_plain_conv([7, 7], 3, 2))),
            ),
        ],
    )
}

/// A toy dense model's structure over `heads`, its levels a reassemble's: a
/// [`toy_patch14_vision_encoder`] backbone, its taps through the final norm,
/// tapped at its four layers (8 channels each, at stride 14: 3x3 on 42x42
/// images); a [`toy_reassemble`] to 4, 5, 6 and 7 channels at strides `7/2`,
/// 7, 14 and 28 (12x12, 6x6, 3x3 and 2x2: the stride-2 conv takes the odd 3
/// to 2, so 28 is nominal); and a top-down fusion whose steps resize the
/// carried level to its neighbour's size (bilinear, corner-aligned),
/// concatenate, and apply a `1x1` [`toy_conv`] to 6. The heads read four
/// levels: 6, 6, 6 and 7 channels.
///
/// A structure draws nothing until `init`: seed the device first for the
/// same weights on every call.
pub fn toy_reassemble_dense_structure(
    heads: Vec<DenseHeadConfig>
) -> DensePredictionStructureConfig {
    let step = |channels: [usize; 2]| {
        PyramidStepConfig::new(
            PyramidResampleConfig::Resize(PyramidResizeConfig::new(
                PyramidResizeTarget::Neighbour,
                InterpolateMode::Linear,
                true,
            )),
            toy_conv(channels, 1, 1),
        )
    };
    DensePredictionStructureConfig::new(
        DenseBackboneConfig::VisionEncoder(VisionEncoderDenseBackboneConfig::new(
            toy_patch14_vision_encoder(),
            true,
        )),
        vec![0, 1, 2, 3],
        PyramidFusionConfig::new(
            vec![4, 5, 6, 7],
            vec![PyramidPassConfig::new(
                PyramidDirection::TopDown,
                vec![step([7 + 6, 6]), step([6 + 5, 6]), step([6 + 4, 6])],
            )],
        ),
        heads,
    )
    .with_reassemble(Some(toy_reassemble(8)))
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
