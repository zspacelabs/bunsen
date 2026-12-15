//! Pre-activation: a norm and an activation before a conv, not after it.

use burn::{
    config::Config,
    module::Module,
    nn::{
        PaddingConfig2d,
        conv::{
            Conv2d,
            Conv2dConfig,
        },
    },
    prelude::Tensor,
    tensor::Device,
};

use crate::{
    blocks::{
        activation::{
            BunsenActivation,
            BunsenActivationConfig,
        },
        conv::ConvBlock2dMeta,
        norm::{
            BunsenNormalization,
            BunsenNormalizationConfig,
        },
    },
    burner::module::ModuleInit,
    errors::{
        BunsenResult,
        WithOkOrPanic,
    },
    ops::conv::Conv2dVariantOptions,
};

/// A norm and an activation over a map, no conv: the config of a
/// [`NormAct`] (a pre-activation unit's first norm).
///
/// ## Discussion
///
/// timm's `BatchNormAct2d`.
#[derive(Config, Debug)]
pub struct NormActConfig {
    /// The norm; its feature count is set to `channels` at init.
    pub norm: BunsenNormalizationConfig,

    /// The activation after the norm; none when `None`.
    #[config(default = "None")]
    pub act: Option<BunsenActivationConfig>,
}

impl NormActConfig {
    /// The norm and activation over `channels`.
    ///
    /// # Errors
    ///
    /// As the norm's `try_init`; [`Constraint`](crate::errors::BunsenErrorCategory::Constraint)
    /// for a last-axis norm
    /// ([`try_check_channels_first`](BunsenNormalizationConfig::try_check_channels_first)).
    pub fn try_init(
        &self,
        channels: usize,
        device: &Device,
    ) -> BunsenResult<NormAct> {
        self.norm
            .try_check_channels_first("NormActConfig", "norm")?;
        Ok(NormAct {
            norm: self
                .norm
                .clone()
                .with_num_features(channels)
                .try_init(device)?,
            act: self.act.as_ref().map(|a| a.try_init(device)).transpose()?,
        })
    }

    /// [`try_init`](Self::try_init), panicking with its error's report.
    ///
    /// # Panics
    ///
    /// When `try_init` fails.
    pub fn init(
        &self,
        channels: usize,
        device: &Device,
    ) -> NormAct {
        self.try_init(channels, device).ok_or_panic()
    }
}

/// `act(norm(x))`; built by [`NormActConfig`].
#[derive(Module, Debug)]
pub struct NormAct {
    /// The norm.
    pub norm: BunsenNormalization,

    /// The activation after it.
    pub act: Option<BunsenActivation>,
}

impl NormAct {
    /// The map, normalized and activated.
    ///
    /// # Arguments
    ///
    /// - `x`: `[batch, channels, height, width]`.
    ///
    /// # Returns
    ///
    /// The same shape.
    pub fn forward(
        &self,
        x: Tensor<4>,
    ) -> Tensor<4> {
        let x = self.norm.forward(x);
        match &self.act {
            Some(act) => act.forward(x),
            None => x,
        }
    }
}

/// A pre-activation conv: an optional norm and activation over its input,
/// then the conv. The config of a [`PreActConv`].
///
/// Implements [`ConvBlock2dMeta`].
///
/// ## Discussion
///
/// timm's `norm_act_layer` and `create_conv2d`, a pre-activation
/// bottleneck's `norm{k}` and `conv{k}`. The [`variant`](Self::variant)
/// carries timm's conv variants: SAME padding and weight standardization.
#[derive(Config, Debug)]
pub struct PreActConvConfig {
    /// The conv.
    pub conv: Conv2dConfig,

    /// The norm before it, over its input; none when `None`. Its feature
    /// count is set to the conv's input channels at init.
    #[config(default = "None")]
    pub norm: Option<BunsenNormalizationConfig>,

    /// The activation after the norm; none when `None`.
    #[config(default = "None")]
    pub act: Option<BunsenActivationConfig>,

    /// The conv variant: SAME padding and weight standardization.
    #[config(default = "Conv2dVariantOptions::new()")]
    pub variant: Conv2dVariantOptions,
}

impl ConvBlock2dMeta for PreActConvConfig {
    fn in_channels(&self) -> usize {
        self.conv.channels[0]
    }

    fn out_channels(&self) -> usize {
        self.conv.channels[1]
    }

    fn groups(&self) -> usize {
        self.conv.groups
    }

    fn stride(&self) -> [usize; 2] {
        self.conv.stride
    }

    fn kernel_size(&self) -> [usize; 2] {
        self.conv.kernel_size
    }

    fn dilation(&self) -> [usize; 2] {
        self.conv.dilation
    }

    fn padding(&self) -> PaddingConfig2d {
        self.conv.padding.clone()
    }

    fn variant(&self) -> Conv2dVariantOptions {
        self.variant
    }
}

impl ModuleInit<PreActConv> for PreActConvConfig {
    /// Builds the conv and its norm.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a SAME-padded
    /// conv with padding of its own; as the norm's `try_init`.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<PreActConv> {
        self.variant
            .try_check("PreActConvConfig", &self.conv.padding)?;
        if let Some(norm) = &self.norm {
            norm.try_check_channels_first("PreActConvConfig", "norm")?;
        }
        Ok(PreActConv {
            norm: self
                .norm
                .clone()
                .map(|n| n.with_num_features(self.in_channels()).try_init(device))
                .transpose()?,
            act: self.act.as_ref().map(|a| a.try_init(device)).transpose()?,
            conv: self.conv.init(device),
            variant: self.variant,
        })
    }
}

/// `conv(act(norm(x)))`; built by [`PreActConvConfig`].
///
/// Implements [`ConvBlock2dMeta`]: the conv's channels and geometry, its
/// norm before it rather than after.
#[derive(Module, Debug)]
pub struct PreActConv {
    /// The norm over the input.
    pub norm: Option<BunsenNormalization>,

    /// The activation after the norm.
    pub act: Option<BunsenActivation>,

    /// The conv.
    pub conv: Conv2d,

    /// The conv variant: SAME padding and weight standardization.
    #[module(skip)]
    pub variant: Conv2dVariantOptions,
}

impl ConvBlock2dMeta for PreActConv {
    fn in_channels(&self) -> usize {
        self.conv.weight.dims()[1] * self.conv.groups
    }

    fn out_channels(&self) -> usize {
        self.conv.weight.dims()[0]
    }

    fn groups(&self) -> usize {
        self.conv.groups
    }

    fn stride(&self) -> [usize; 2] {
        self.conv.stride
    }

    fn kernel_size(&self) -> [usize; 2] {
        self.conv.kernel_size
    }

    fn dilation(&self) -> [usize; 2] {
        self.conv.dilation
    }

    fn padding(&self) -> PaddingConfig2d {
        self.conv.padding.clone()
    }

    fn variant(&self) -> Conv2dVariantOptions {
        self.variant
    }
}

impl PreActConv {
    /// The input, normalized, activated and convolved, with `f` run on the
    /// conv's output (where a regularizer goes).
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, in_channels, in_height, in_width]`.
    /// - `f`: an endofunction over the conv's output.
    ///
    /// # Returns
    ///
    /// `[batch, out_channels, out_height, out_width]`.
    pub fn map_forward<F>(
        &self,
        input: Tensor<4>,
        f: F,
    ) -> Tensor<4>
    where
        F: FnOnce(Tensor<4>) -> Tensor<4>,
    {
        let [batch] = crate::contracts::unpack_shape_contract!(
            ["batch", "in_channels", _, _],
            &input.dims(),
            &["batch"],
            &[("in_channels", self.in_channels())]
        );
        let x = match &self.norm {
            Some(norm) => norm.forward(input),
            None => input,
        };
        let x = match &self.act {
            Some(act) => act.forward(x),
            None => x,
        };
        let x = self.variant.forward(&self.conv, x);
        let x = f(x);
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "out_channels", _, _],
            &x.dims(),
            &[("batch", batch), ("out_channels", self.out_channels())]
        );
        #[cfg(not(any(debug_assertions, test)))]
        let _ = batch;
        x
    }

    /// The input, normalized, activated and convolved.
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, in_channels, in_height, in_width]`.
    ///
    /// # Returns
    ///
    /// `[batch, out_channels, out_height, out_width]`.
    pub fn forward(
        &self,
        input: Tensor<4>,
    ) -> Tensor<4> {
        self.map_forward(input, |x| x)
    }
}
