//! The Conformer encoder: depthwise-striding subsampling, then a stack.
use burn::config::Config;

use super::{
    ConformerBlockConfig,
    ConformerTransformerConfig,
};
use crate::{
    blocks::{
        signals::{
            DwStridingSubsamplingConfig,
            DwStridingSubsamplingMeta,
            EncoderSubsamplingConfig,
        },
        transformers::encoders::SubsampledEncoderConfig,
    },
    burner::module::ToStructureConfig,
    errors::BunsenResult,
};

/// Common meta for [`ConformerEncoderConfig`].
pub trait ConformerEncoderMeta {
    /// The model width.
    fn d_model(&self) -> usize;

    /// The number of Conformer blocks.
    fn n_layers(&self) -> usize;

    /// The time reduction of the subsampling.
    fn subsampling_factor(&self) -> usize;
}

/// The Conformer encoder, as a policy:
/// [`DwStridingSubsampling`](crate::blocks::signals::DwStridingSubsampling) (8x
/// over time by default), then a
/// [`ConformerTransformer`](super::ConformerTransformer), the stack of
/// [`ConformerBlock`](super::ConformerBlock)s sharing one relative-position
/// table. It lowers to a [`SubsampledEncoderConfig`], and builds a
/// [`SubsampledEncoder`](crate::blocks::transformers::encoders::SubsampledEncoder) fed the
/// striding's own `[batch, n_mels, time]`.
///
/// Implements [`ConformerEncoderMeta`].
///
/// ## Discussion
///
/// This is the `FastConformer` encoder (Rybakov et al. 2023), the encoder of
/// NVIDIA's Parakeet and Canary models, and of Sortformer v2's.
/// [`scale_input`](Self::scale_input) is `NeMo`'s `xscaling`.
#[derive(Config, Debug)]
pub struct ConformerEncoderConfig {
    /// The subsampling front of the encoder.
    pub subsampling: DwStridingSubsamplingConfig,

    /// The block every layer is built from.
    pub block: ConformerBlockConfig,

    /// The number of Conformer blocks.
    pub n_layers: usize,

    /// Whether the subsampled input is scaled by `sqrt(d_model)`.
    #[config(default = false)]
    pub scale_input: bool,
}

impl ConformerEncoderMeta for ConformerEncoderConfig {
    fn d_model(&self) -> usize {
        self.block.d_model
    }

    fn n_layers(&self) -> usize {
        self.n_layers
    }

    fn subsampling_factor(&self) -> usize {
        self.subsampling.factor()
    }
}

impl ConformerEncoderConfig {
    /// The stack's config: `n_layers` of `block`, scaled as `scale_input`
    /// says.
    pub fn transformer(&self) -> ConformerTransformerConfig {
        ConformerTransformerConfig::new(self.block.clone(), self.n_layers)
            .with_scale_input(self.scale_input)
    }
}

impl ToStructureConfig for ConformerEncoderConfig {
    type Structure = SubsampledEncoderConfig;

    fn try_to_structure(&self) -> BunsenResult<SubsampledEncoderConfig> {
        Ok(SubsampledEncoderConfig::new(
            EncoderSubsamplingConfig::DwStriding(self.subsampling.clone()),
            self.transformer().into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use burn::Tensor;
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::transformers::encoders::{
            SubsampledEncoder,
            SubsampledEncoderMeta,
        },
        burner::module::ModuleInit,
        errors::testing::ErrorMatcher,
        support::testing::{
            assert_meta,
            cpu_device,
            seeded_tensor,
        },
    };

    /// The config and the encoder agree on the meta, and the forward subsamples
    /// the frames and their lengths by the subsampling's factor.
    #[test]
    #[serial]
    fn test_meta() {
        let config = ConformerEncoderConfig::new(
            DwStridingSubsamplingConfig::new(24, 4, 16),
            ConformerBlockConfig::new(16, 2, 32, 5),
            2,
        );
        let module: SubsampledEncoder = config.init(&cpu_device());
        assert_meta!([config, module] agree => d_model, n_layers, subsampling_factor);

        let (y, lengths) = module.forward(Tensor::zeros([1, 24, 20], &cpu_device()), None);
        assert_eq!(y.dims(), [1, 3, 16]);
        assert_eq!(lengths, [3]);
    }

    /// A small encoder that scales its input.
    fn scaling_encoder() -> SubsampledEncoder {
        ConformerEncoderConfig::new(
            DwStridingSubsamplingConfig::new(24, 4, 16),
            ConformerBlockConfig::new(16, 2, 32, 5),
            2,
        )
        .with_scale_input(true)
        .init(&cpu_device())
    }

    /// `forward` is exactly `pre_encode` then `forward_pre_encoded`, with and
    /// without lengths; the pre-encode is the subsampling alone, the scaling
    /// left to the second half.
    #[test]
    #[serial]
    fn test_split_composes() {
        use burn::tensor::Distribution;
        let device = cpu_device();
        let encoder = scaling_encoder();
        let features = seeded_tensor::<3>(101, [2, 24, 40], Distribution::Default, &device);

        let (whole, whole_lengths) = encoder.forward(features.clone(), None);
        let (embs, lengths) = encoder.pre_encode(features.clone(), None);
        assert_eq!(lengths, whole_lengths);
        let (subsampled, _) = encoder.subsampling.forward(features.clone(), None);
        embs.to_data().assert_eq(&subsampled.to_data(), true);
        encoder
            .forward_pre_encoded(embs, None)
            .to_data()
            .assert_eq(&whole.to_data(), true);

        let given = [40, 26];
        let (whole, whole_lengths) = encoder.forward(features.clone(), Some(&given));
        let (embs, lengths) = encoder.pre_encode(features, Some(&given));
        assert_eq!(lengths, whole_lengths);
        assert_eq!(lengths, [encoder.output_len(40), encoder.output_len(26)]);
        encoder
            .forward_pre_encoded(embs, Some(&lengths))
            .to_data()
            .assert_eq(&whole.to_data(), true);
    }

    /// The length mask survives the split: a short item's valid frames,
    /// batched behind a longer one and masked, are what it gives alone.
    #[test]
    #[serial]
    fn test_split_masks_padding() {
        use burn::tensor::{
            Distribution,
            Tolerance,
        };
        let device = cpu_device();
        let encoder = scaling_encoder();
        let embs = seeded_tensor::<3>(102, [2, 10, 16], Distribution::Default, &device);
        let lengths = [10, 6];

        let batched = encoder.forward_pre_encoded(embs.clone(), Some(&lengths));
        let alone = encoder.forward_pre_encoded(embs.slice([1..2, 0..6]), None);
        batched
            .slice([1..2, 0..6])
            .to_data()
            .assert_approx_eq::<f32>(&alone.to_data(), Tolerance::absolute(1e-5));
    }

    /// A subsampling whose width is not the blocks' `d_model` is `Constraint`.
    #[test]
    fn test_widths_must_agree() {
        let config = ConformerEncoderConfig::new(
            DwStridingSubsamplingConfig::new(24, 4, 12),
            ConformerBlockConfig::new(16, 2, 32, 5),
            2,
        );
        ErrorMatcher::constraint().assert_err(&ModuleInit::<SubsampledEncoder>::try_init(
            &config,
            &cpu_device(),
        ));
    }
}
