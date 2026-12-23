//! [`VoxCpmVocoderConfig`]: `VoxCPM`'s vocoder.

use alloc::{
    format,
    vec::Vec,
};

use burn::{
    config::Config,
    prelude::Device,
};

use crate::{
    blocks::{
        activation::SnakeActivationConfig,
        signals::{
            DacDecoder,
            DacDecoderBlockConfig,
            DacDecoderConfig,
            DacResidualUnitConfig,
        },
    },
    burner::module::ModuleInit,
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
    },
};

/// The dilations of each block's residual units, in order.
pub const VOXCPM_VOCODER_DILATIONS: [usize; 3] = [1, 3, 9];

/// The taps of the vocoder's input, output and dilated convolutions.
pub const VOXCPM_VOCODER_KERNEL: usize = 7;

/// Config for `VoxCPM`'s vocoder (its audio VAE's decoder): latents of
/// [`latent_width`](Self::latent_width) to a waveform, through blocks that
/// each upsample by their rate and halve the width.
///
/// It builds a [`DacDecoder`]
/// ([`dac_decoder_config`](Self::dac_decoder_config)): plain Snake (its
/// epsilon `1e-9`); a separable input and depthwise residual units under
/// [`depthwise`](Self::depthwise); an affine per channel before each block
/// under [`block_affine`](Self::block_affine); every convolution of
/// [`VOXCPM_VOCODER_KERNEL`] taps but the upsamplers' (`2r` for a rate `r`)
/// and the pointwise ones; residual units of dilations
/// [`VOXCPM_VOCODER_DILATIONS`]; and a `tanh` on the output.
///
/// ## Discussion
///
/// The fields are `VoxCPM`'s `AudioVAEConfig`'s decoder's: `latent_dim`,
/// `decoder_dim`, `decoder_rates` and `depthwise`. The block affine is its
/// sample-rate condition (`cond_type` `scale_bias`) at one sample rate,
/// folded into a scale and a bias per channel, as Caramel-2 stores it.
#[derive(Config, Debug)]
pub struct VoxCpmVocoderConfig {
    /// The latent width, `L` (`latent_dim`, the model's `feat_dim`).
    pub latent_width: usize,

    /// The width, `V` (`decoder_dim`): the first block's input; each block
    /// halves it.
    pub width: usize,

    /// Each block's upsampling rate, in order (`decoder_rates`).
    pub rates: Vec<usize>,

    /// Whether the input is separable (a depthwise convolution over the
    /// latents, then a pointwise one into the width) and the residual units'
    /// dilated convolutions depthwise (`depthwise`). On by default.
    #[config(default = true)]
    pub depthwise: bool,

    /// Whether an affine per channel runs before each block's activation
    /// (the folded sample-rate condition). On by default.
    #[config(default = true)]
    pub block_affine: bool,
}

impl VoxCpmVocoderConfig {
    /// Output samples per latent: the rates, multiplied.
    pub fn hop(&self) -> usize {
        self.rates.iter().product()
    }

    /// The [`DacDecoderConfig`] this vocoder is.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for no
    /// latents, no rates or a rate of 0, or a width its blocks do not halve
    /// evenly.
    pub fn dac_decoder_config(&self) -> BunsenResult<DacDecoderConfig> {
        const OWNER: &str = "VoxCpmVocoderConfig";
        for (field, empty) in [
            ("latent_width", self.latent_width == 0),
            ("rates", self.rates.is_empty() || self.rates.contains(&0)),
        ] {
            if empty {
                return Err(ConstraintError::zero_or_empty(OWNER, field).into());
            }
        }
        let halvings = self.rates.len() as u32;
        let of = 1usize.checked_shl(halvings).unwrap_or(0);
        if self.width == 0 || of == 0 || !self.width.is_multiple_of(of) {
            return Err(ConstraintError::new(
                OWNER,
                "width",
                Rule::NotMultiple {
                    value: self.width,
                    of: format!("2^{halvings} ({halvings} halving blocks)"),
                },
            )
            .into());
        }
        let blocks = self
            .rates
            .iter()
            .enumerate()
            .map(|(i, &rate)| {
                let [c_in, c_out] = [self.width >> i, self.width >> (i + 1)];
                let groups = if self.depthwise { c_out } else { 1 };
                DacDecoderBlockConfig::new(
                    [c_in, c_out],
                    rate,
                    2 * rate,
                    VOXCPM_VOCODER_DILATIONS
                        .into_iter()
                        .map(|d| {
                            DacResidualUnitConfig::new(c_out, d)
                                .with_kernel(VOXCPM_VOCODER_KERNEL)
                                .with_groups(groups)
                        })
                        .collect(),
                )
                .with_input_affine(self.block_affine)
            })
            .collect();
        Ok(DacDecoderConfig::new(self.latent_width, self.width, blocks)
            .with_in_kernel(VOXCPM_VOCODER_KERNEL)
            .with_out_kernel(VOXCPM_VOCODER_KERNEL)
            .with_snake(SnakeActivationConfig::new(0))
            .with_in_groups(if self.depthwise { self.latent_width } else { 1 })
            .with_input_pointwise(self.depthwise)
            .with_output_tanh(true))
    }
}

impl ModuleInit<DacDecoder> for VoxCpmVocoderConfig {
    /// # Errors
    /// As [`dac_decoder_config`](VoxCpmVocoderConfig::dac_decoder_config) and
    /// the decoder's build.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<DacDecoder> {
        self.dac_decoder_config()?.try_init(device)
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            activation::SnakeActivationMeta,
            signals::{
                DacDecoderBlockMeta,
                DacDecoderMeta,
                DacResidualUnitMeta,
            },
        },
        errors::BunsenErrorCategory,
        support::testing::{
            assert_meta,
            cpu_device,
        },
    };

    /// Caramel-2's vocoder: latents of 64, width 2048, six blocks to 32
    /// channels, 1920 samples a latent (derived: 8 · 6 · 5 · 2 · 2 · 2).
    #[test]
    fn test_caramel_shape() {
        let config = VoxCpmVocoderConfig::new(64, 2048, vec![8, 6, 5, 2, 2, 2]);
        assert_eq!(config.hop(), 1920);
        let dac = config.dac_decoder_config().unwrap();
        assert_meta!([dac] => {
            latent_width: 64,
            width: 2048,
            factors: vec![8, 6, 5, 2, 2, 2],
            out_width: 32,
            in_kernel: 7,
            in_groups: 64,
            input_pointwise: true,
            out_kernel: 7,
            output_tanh: true,
            factor: 1920,
        });
        let block = &dac.blocks[0];
        assert_meta!([block] => {
            channels: [2048, 1024],
            factor: 8,
            kernel: 16,
            dilations: vec![1, 3, 9],
            input_affine: true,
        });
        let unit = &block.residuals[2];
        assert_meta!([unit] => {
            channels: 1024,
            dilation: 9,
            kernel: 7,
            groups: 1024,
            pointwise_kernel: 1,
        });
        assert!(!dac.snake.separate_magnitude() && !dac.snake.log_scale());
        assert_eq!(dac.snake.epsilon, 1e-9);
    }

    /// Without its options, the vocoder is a dense DAC decoder with
    /// `VoxCPM`'s activation and `tanh`.
    #[test]
    #[serial]
    fn test_options_off() {
        let config = VoxCpmVocoderConfig::new(4, 8, vec![2, 3])
            .with_depthwise(false)
            .with_block_affine(false);
        let dac = config.dac_decoder_config().unwrap();
        assert_meta!([dac] => { in_groups: 1, input_pointwise: false, output_tanh: true });
        assert!(dac.blocks.iter().all(|b| !b.input_affine));
        assert!(dac.blocks[1].residuals.iter().all(|u| u.groups == 1));
        let decoder = config.init(&cpu_device());
        assert_meta!([decoder] => { latent_width: 4, width: 8, out_width: 2, factor: 6 });
    }

    /// A width its blocks do not halve evenly, no rates and no latents are
    /// refused.
    #[test]
    fn test_refused() {
        for config in [
            VoxCpmVocoderConfig::new(4, 12, vec![2, 2, 2]),
            VoxCpmVocoderConfig::new(4, 8, vec![]),
            VoxCpmVocoderConfig::new(4, 8, vec![2, 0]),
            VoxCpmVocoderConfig::new(0, 8, vec![2]),
        ] {
            let err = config.dac_decoder_config().unwrap_err();
            assert_eq!(err.category(), BunsenErrorCategory::Constraint, "{err}");
        }
    }
}
