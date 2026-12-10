//! The Conformer's convolution module.
use burn::{
    Tensor,
    config::Config,
    module::Module,
    nn::{
        BatchNormConfig,
        PaddingConfig1d,
        conv::{
            Conv1d,
            Conv1dConfig,
        },
    },
    prelude::Bool,
    tensor::{
        Device,
        activation::glu,
    },
};

use crate::{
    blocks::{
        activation::BunsenActivationConfig,
        conv::{
            ConvBlock1d,
            ConvBlock1dConfig,
        },
        norm::BunsenNormalizationConfig,
    },
    burner::module::ModuleInit,
    errors::BunsenResult,
};

/// Common meta for [`ConformerConvolution`] and
/// [`ConformerConvolutionConfig`].
pub trait ConformerConvolutionMeta {
    /// The channel width.
    fn d_model(&self) -> usize;

    /// The depthwise convolution's kernel size; odd.
    fn kernel_size(&self) -> usize;
}

/// Config for [`ConformerConvolution`].
///
/// Implements [`ConformerConvolutionMeta`].
#[derive(Config, Debug)]
pub struct ConformerConvolutionConfig {
    /// The channel width.
    pub d_model: usize,

    /// The depthwise convolution's kernel size; odd, so the output keeps the
    /// input's length.
    pub kernel_size: usize,

    /// Whether the three convolutions carry a bias.
    #[config(default = true)]
    pub bias: bool,

    /// The depthwise convolution's norm, its width filled in: a batch norm,
    /// the paper's.
    #[config(default = "BunsenNormalizationConfig::Batch(BatchNormConfig::new(0))")]
    pub norm: BunsenNormalizationConfig,

    /// The activation after the depthwise norm: `SiLU`, the paper's.
    #[config(default = "BunsenActivationConfig::Silu")]
    pub act: BunsenActivationConfig,
}

impl ConformerConvolutionMeta for ConformerConvolutionConfig {
    fn d_model(&self) -> usize {
        self.d_model
    }

    fn kernel_size(&self) -> usize {
        self.kernel_size
    }
}

impl ModuleInit<ConformerConvolution> for ConformerConvolutionConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<ConformerConvolution> {
        let c = self.d_model;
        let pad = (self.kernel_size - 1) / 2;
        Ok(ConformerConvolution {
            pointwise_conv1: Conv1dConfig::new(c, 2 * c, 1)
                .with_bias(self.bias)
                .init(device),
            depthwise: ConvBlock1dConfig::new(
                Conv1dConfig::new(c, c, self.kernel_size)
                    .with_groups(c)
                    .with_padding(PaddingConfig1d::Explicit(pad, pad))
                    .with_bias(self.bias),
            )
            .with_norm(Some(self.norm.clone().with_num_features(c)))
            .with_act(Some(self.act.clone()))
            .try_init(device)?,
            pointwise_conv2: Conv1dConfig::new(c, c, 1).with_bias(self.bias).init(device),
        })
    }
}

/// The Conformer's convolution module.
///
/// Pointwise convolution to twice the width, GLU over the channels, a
/// depthwise convolution with its norm (batch) and activation (`SiLU`), and a
/// pointwise convolution back.
///
/// Built by [`ConformerConvolutionConfig`].
/// Implements [`ConformerConvolutionMeta`].
///
/// ## Discussion
///
/// This is the convolution module of Gulati et al. (2020), figure 2.
#[derive(Module, Debug)]
pub struct ConformerConvolution {
    /// `d_model -> 2 * d_model`, kernel 1.
    pub pointwise_conv1: Conv1d,

    /// The depthwise convolution, its norm and its activation.
    pub depthwise: ConvBlock1d,

    /// `d_model -> d_model`, kernel 1.
    pub pointwise_conv2: Conv1d,
}

impl ConformerConvolutionMeta for ConformerConvolution {
    fn d_model(&self) -> usize {
        self.pointwise_conv2.weight.dims()[0]
    }

    fn kernel_size(&self) -> usize {
        self.depthwise.conv.kernel_size
    }
}

impl ConformerConvolution {
    /// Applies the module.
    ///
    /// # Arguments
    /// * `x` - `[batch, time, d_model]`.
    /// * `valid` - `[batch, time]`, true at the frames that are not padding.
    ///   Padding frames are zeroed before the depthwise convolution, so they do
    ///   not leak into the frames beside them. `None` means none is.
    ///
    /// # Returns
    /// `[batch, time, d_model]`.
    pub fn forward(
        &self,
        x: Tensor<3>,
        valid: Option<Tensor<2, Bool>>,
    ) -> Tensor<3> {
        #[cfg(any(debug_assertions, test))]
        let [batch, time] = crate::contracts::unpack_shape_contract!(
            ["batch", "time", "d_model"],
            &x.dims(),
            &["batch", "time"],
            &[("d_model", self.d_model())],
        );
        #[cfg(any(debug_assertions, test))]
        if let Some(valid) = &valid {
            crate::contracts::assert_shape_contract_periodically!(
                ["batch", "time"],
                &valid.dims(),
                &[("batch", batch), ("time", time)],
            );
        }

        let x = glu(self.pointwise_conv1.forward(x.swap_dims(1, 2)), 1);
        let x = match valid {
            Some(valid) => x.mask_fill(valid.bool_not().unsqueeze_dim::<3>(1), 0.0),
            None => x,
        };
        let x = self.depthwise.forward(x);
        let y = self.pointwise_conv2.forward(x).swap_dims(1, 2);

        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "time", "d_model"],
            &y.dims(),
            &[
                ("batch", batch),
                ("time", time),
                ("d_model", self.d_model())
            ],
        );

        y
    }
}

#[cfg(test)]
mod tests {
    use serial_test::serial;

    use super::*;
    use crate::support::testing::{
        assert_meta,
        cpu_device,
    };

    /// The config and the module agree on the meta, and the forward keeps the
    /// input's shape.
    #[test]
    #[serial]
    fn test_meta() {
        let config = ConformerConvolutionConfig::new(6, 5).with_bias(false);
        let module: ConformerConvolution = config.init(&cpu_device());
        assert_meta!([config, module] agree => d_model, kernel_size);

        let y = module.forward(Tensor::zeros([2, 7, 6], &cpu_device()), None);
        assert_eq!(y.dims(), [2, 7, 6]);
    }
}
