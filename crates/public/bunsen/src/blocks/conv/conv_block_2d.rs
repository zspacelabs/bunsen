//! `ConvBlock2d`: a conv/norm/activation block.

use burn::{
    config::Config,
    module::{
        Module,
        ModuleMapper,
        Param,
    },
    nn::{
        PaddingConfig2d,
        conv::{
            Conv2d,
            Conv2dConfig,
        },
    },
    prelude::Tensor,
    tensor::{
        DType,
        Device,
        FloatDType,
    },
};

use crate::{
    blocks::{
        activation::{
            BunsenActivation,
            BunsenActivationConfig,
        },
        norm::{
            BunsenNormalization,
            BunsenNormalizationConfig,
        },
    },
    burner::module::{
        ModuleInit,
        module_float_dtype,
    },
    contracts::unpack_shape_contract,
    errors::{
        BunsenResult,
        ConstraintError,
    },
    ops::conv::{
        Conv2dVariantOptions,
        try_conv_output_shape,
    },
};

/// [`ConvBlock2d`] Meta.
pub trait ConvBlock2dMeta {
    /// Number of input channels.
    fn in_channels(&self) -> usize;

    /// Number of output channels.
    fn out_channels(&self) -> usize;

    /// Number of groups.
    fn groups(&self) -> usize;

    /// Returns the stride; `[height, width]`.
    fn stride(&self) -> [usize; 2];

    /// Returns the kernel size; `[height, width]`.
    fn kernel_size(&self) -> [usize; 2];

    /// Returns the dilation; `[height, width]`.
    fn dilation(&self) -> [usize; 2];

    /// Returns the padding configuration.
    fn padding(&self) -> PaddingConfig2d;

    /// The conv variant: SAME padding and weight standardization.
    fn variant(&self) -> Conv2dVariantOptions;

    /// Predicts the output resolution for a given input resolution.
    ///
    /// Computes the true 2D convolution output resolution, factoring in the
    /// kernel size, padding, dilation, and stride, independently per spatial
    /// dimension:
    ///
    /// ```text
    /// out = floor((in + total_padding - dilation*(kernel_size - 1) - 1) / stride) + 1
    /// ```
    ///
    /// # Arguments
    ///
    /// * `input_resolution` - The input resolution `[in_height, in_width]`.
    ///
    /// # Returns
    ///
    /// The predicted output resolution `[out_height, out_width]`.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) if there is no
    /// legal output resolution (the kernel does not fit the padded input).
    /// The message names the input resolution and the convolution geometry.
    fn try_output_resolution(
        &self,
        input_resolution: [usize; 2],
    ) -> BunsenResult<[usize; 2]> {
        let stride = self.stride();
        let kernel_size = self.kernel_size();
        let dilation = self.dilation();
        let same = self
            .variant()
            .same_padding(input_resolution, kernel_size, stride, dilation);
        let total_padding = match self.padding() {
            PaddingConfig2d::Valid => same.unwrap_or([0, 0]),
            // `Explicit` is `(top, left, bottom, right)`.
            PaddingConfig2d::Explicit(top, left, bottom, right) => [top + bottom, left + right],
            // Matches burn's same-padding (`calculate_same_padding`), which
            // targets `out = ceil(in / stride)` and ignores dilation.
            PaddingConfig2d::Same => {
                let mut pads = [0; 2];
                for d in 0..2 {
                    let out = input_resolution[d].div_ceil(stride[d]);
                    pads[d] = (out.saturating_sub(1) * stride[d] + kernel_size[d])
                        .saturating_sub(input_resolution[d]);
                }
                pads
            }
        };
        // Fold the (possibly asymmetric) total padding into the effective input
        // resolution so we can reuse the symmetric `try_conv_output_shape`.
        let effective = [
            input_resolution[0] + total_padding[0],
            input_resolution[1] + total_padding[1],
        ];
        try_conv_output_shape(effective, kernel_size, stride, [0, 0], dilation).map_err(|_| {
            ConstraintError::custom(
                "ConvBlock2d",
                "input_resolution",
                format!(
                    "{input_resolution:?} has no legal output resolution with kernel_size \
                     {kernel_size:?}, stride {stride:?}, dilation {dilation:?}, padding {:?}",
                    self.padding(),
                ),
            )
            .into()
        })
    }
}

/// [`ConvBlock2d`] Config.
///
/// Implements [`ConvBlock2dMeta`].
///
/// Auto-matches the norm layer input channels
/// to the conv layer's output channels.
///
/// ## Discussion
///
/// The [`variant`](Self::variant) carries timm's conv variants: SAME padding
/// and weight standardization.
#[derive(Config, Debug)]
pub struct ConvBlock2dConfig {
    /// The [`Conv2d`] config.
    pub conv: Conv2dConfig,

    /// The [`BunsenNormalization`] config.
    pub norm: Option<BunsenNormalizationConfig>,

    /// The [`BunsenActivation`] config.
    #[config(default = "Some(BunsenActivationConfig::Relu)")]
    pub act: Option<BunsenActivationConfig>,

    /// The conv variant: SAME padding and weight standardization.
    #[config(default = "Conv2dVariantOptions::new()")]
    pub variant: Conv2dVariantOptions,

    /// The dtype the norm and the activation compute in for a narrower input
    /// (an f16 or bf16 one): an f32 island. Each op, so computed, rounds to
    /// the input's dtype once, where in the half dtype each of its steps
    /// would. `None`: the input's dtype (each op in its parameters' dtype).
    ///
    /// The norm computes without casting its parameters when they are placed
    /// in this dtype ([`ConvBlock2d::widen_norms`]); else it casts them each
    /// call.
    #[config(default = "Some(FloatDType::F32)")]
    pub epilogue_dtype: Option<FloatDType>,
}

impl ConvBlock2dMeta for ConvBlock2dConfig {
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

impl ConvBlock2dConfig {
    /// A bias-free `kernel x kernel` conv from `channels[0]` to
    /// `channels[1]` at `stride`, padded `kernel / 2` on every side; no norm,
    /// and no activation.
    ///
    /// The padding keeps an odd kernel's size at stride 1 and halves it,
    /// rounding up, at stride 2.
    ///
    /// ```
    /// use bunsen::blocks::conv::{
    ///     ConvBlock2dConfig,
    ///     ConvBlock2dMeta,
    /// };
    ///
    /// let block = ConvBlock2dConfig::padded([8, 16], 3, 2);
    /// assert_eq!(block.try_output_resolution([7, 8]).unwrap(), [4, 4]);
    /// ```
    pub fn padded(
        channels: [usize; 2],
        kernel: usize,
        stride: usize,
    ) -> Self {
        let pad = kernel / 2;
        Self::new(
            Conv2dConfig::new(channels, [kernel, kernel])
                .with_stride([stride, stride])
                .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
                .with_bias(false),
        )
        .with_norm(None)
        .with_act(None)
    }

    /// Adjust the norm features to match the conv output size.
    ///
    /// [`Self::init`] does this automatically.
    pub fn match_norm_features(self) -> Self {
        let features = self.out_channels();
        let norm = self.norm.map(|config| config.with_num_features(features));
        Self { norm, ..self }
    }
}

/// Auto-matches the norm layer input channels
/// to the conv layer's output channels.
///
/// # Errors
///
/// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a SAME-padded
/// conv with padding of its own, or a last-axis norm
/// ([`try_check_channels_first`](BunsenNormalizationConfig::try_check_channels_first)).
impl ModuleInit<ConvBlock2d> for ConvBlock2dConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<ConvBlock2d> {
        self.variant
            .try_check("ConvBlock2dConfig", &self.conv.padding)?;
        if let Some(norm) = &self.norm {
            norm.try_check_channels_first("ConvBlock2dConfig", "norm")?;
        }
        let out_channels = self.out_channels();
        Ok(ConvBlock2d {
            conv: self.conv.init(device),
            norm: self
                .norm
                .as_ref()
                .map(|config| {
                    config
                        .clone()
                        .with_num_features(out_channels)
                        .try_init(device)
                })
                .transpose()?,
            act: self
                .act
                .as_ref()
                .map(|config| config.try_init(device))
                .transpose()?,
            variant: self.variant,
            epilogue_dtype: self.epilogue_dtype,
        })
    }
}

/// Sequenced conv/norm/activation block.
///
/// A [`ConvBlock2d`] module is:
/// * a [`Conv2d`] layer,
/// * an optional [`BunsenNormalization`] layer,
/// * an optional [`BunsenActivation`] layer.
///
/// With support for hooking the forward method,
/// to run code between the norm and activation layers.
///
/// Implements [`ConvBlock2dMeta`].
///
/// Built by [`ConvBlock2dConfig`].
///
/// ## Discussion
///
/// The [`variant`](Self::variant) carries timm's conv variants: SAME padding
/// and weight standardization.
#[derive(Module, Debug)]
pub struct ConvBlock2d {
    /// Internal Conv2d layer.
    pub conv: Conv2d,

    /// Internal Norm Layer.
    pub norm: Option<BunsenNormalization>,

    /// Activation layer.
    pub act: Option<BunsenActivation>,

    /// The conv variant: SAME padding and weight standardization.
    #[module(skip)]
    pub variant: Conv2dVariantOptions,

    /// The dtype the norm and the activation compute in for a narrower
    /// input ([`ConvBlock2dConfig::epilogue_dtype`]).
    #[module(skip)]
    pub epilogue_dtype: Option<FloatDType>,
}

impl ConvBlock2dMeta for ConvBlock2d {
    fn in_channels(&self) -> usize {
        self.conv.weight.dims()[1] * self.groups()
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

impl ConvBlock2d {
    /// Forward Pass.
    ///
    /// Applies the conv/norm/act layers in sequence:
    ///
    /// ```rust,ignore
    /// let x = self.conv.forward(input);
    /// let x = match &self.norm {
    ///     Some(n) => n.forward(x),
    ///     None => x,
    /// };
    /// let x = match &self.act {
    ///     Some(a) => a.forward(x),
    ///     None => x,
    /// };
    /// return x
    /// ```
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, in_channels, in_height, in_width]`.
    ///
    /// # Returns
    ///
    /// `[batch, out_channels, out_height, out_width]`, where the output
    /// resolution is predicted by [`ConvBlock2dMeta::try_output_resolution`].
    pub fn forward(
        &self,
        input: Tensor<4>,
    ) -> Tensor<4> {
        self.forward_with(input, None::<fn(Tensor<4>) -> Tensor<4>>)
    }

    /// Mapping Forward Pass.
    ///
    /// Applies the callback fn after normalization but before activation.
    ///
    /// ```rust,ignore
    /// let x = self.conv.forward(input);
    /// let x = match &self.norm {
    ///     Some(n) => n.forward(x),
    ///     None => x,
    /// };
    /// let x = f(x);
    /// let x = match &self.act {
    ///     Some(a) => a.forward(x),
    ///     None => x,
    /// };
    /// return x
    /// ```
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, in_channels, in_height, in_width]`.
    /// - `f`: a callback endofunction over the normalized conv output, from and
    ///   to `[batch, out_channels, out_height, out_width]`.
    ///
    /// # Returns
    ///
    /// `[batch, out_channels, out_height, out_width]`, where the output
    /// resolution is predicted by [`ConvBlock2dMeta::try_output_resolution`].
    pub fn map_forward<F>(
        &self,
        input: Tensor<4>,
        f: F,
    ) -> Tensor<4>
    where
        F: FnOnce(Tensor<4>) -> Tensor<4>,
    {
        self.forward_with(input, Some(f))
    }

    /// [`map_forward`](Self::map_forward), the callback optional: without
    /// one, an f32-island epilogue runs its norm and activation in one
    /// region, rounding once.
    fn forward_with<F>(
        &self,
        input: Tensor<4>,
        f: Option<F>,
    ) -> Tensor<4>
    where
        F: FnOnce(Tensor<4>) -> Tensor<4>,
    {
        let [batch, in_height, in_width] = unpack_shape_contract!(
            ["batch", "in_channels", "in_height", "in_width"],
            &input.dims(),
            &["batch", "in_height", "in_width"],
            &[("in_channels", self.in_channels())]
        );
        // True conv arithmetic; factors in kernel size, padding, and dilation.
        #[cfg(any(debug_assertions, test))]
        use crate::errors::WithOkOrPanic;
        #[cfg(any(debug_assertions, test))]
        let [out_height, out_width] = self
            .try_output_resolution([in_height, in_width])
            .ok_or_panic();
        #[cfg(not(any(debug_assertions, test)))]
        let _ = (batch, in_height, in_width);
        let x = self.variant.forward(&self.conv, input);

        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "out_channels", "out_height", "out_width"],
            &x.dims(),
            &[
                ("batch", batch),
                ("out_channels", self.out_channels()),
                ("out_height", out_height),
                ("out_width", out_width)
            ]
        );

        let x = self.epilogue(x, f);

        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "out_channels", "out_height", "out_width"],
            &x.dims(),
            &[
                ("batch", batch),
                ("out_channels", self.out_channels()),
                ("out_height", out_height),
                ("out_width", out_width)
            ]
        );

        x
    }
}

impl ConvBlock2d {
    /// The norm, the callback and the activation over the conv's output `x`.
    ///
    /// Under an f32 island ([`epilogue_dtype`](Self::epilogue_dtype) wider
    /// than `x`), the norm and the activation compute in the island's dtype:
    /// without a callback, in one region, `x` cast in and the result cast
    /// back once; around a callback, which takes and gives `x`'s dtype,
    /// rounding after each. Otherwise each op computes in its parameters'
    /// dtype, cast to and from `x`'s where they differ.
    fn epilogue<F>(
        &self,
        x: Tensor<4>,
        f: Option<F>,
    ) -> Tensor<4>
    where
        F: FnOnce(Tensor<4>) -> Tensor<4>,
    {
        let dtype = x.dtype();
        let island = self
            .epilogue_dtype
            .map(DType::from)
            .filter(|&island| float_bits(island) > float_bits(dtype));
        let at = |x: Tensor<4>, compute: DType| match &self.norm {
            Some(norm) => norm.forward_at(x, compute),
            None => x,
        };
        match island {
            Some(island) => {
                let y = at(x.cast(island), island);
                let y = match f {
                    Some(f) => f(y.cast(dtype)).cast(island),
                    None => y,
                };
                self.activate(y).cast(dtype)
            }
            None => {
                let own = self
                    .norm
                    .as_ref()
                    .and_then(module_float_dtype)
                    .map_or(dtype, DType::from);
                let x = at(x, own);
                let x = match f {
                    Some(f) => f(x),
                    None => x,
                };
                self.activate(x)
            }
        }
    }

    /// The activation over `x`, computed in `x`'s dtype, or, for an
    /// activation with parameters of another dtype, in theirs.
    fn activate(
        &self,
        x: Tensor<4>,
    ) -> Tensor<4> {
        let Some(act) = &self.act else {
            return x;
        };
        match module_float_dtype(act).map(DType::from) {
            Some(own) if own != x.dtype() => {
                let dtype = x.dtype();
                act.forward(x.cast(own)).cast(dtype)
            }
            _ => act.forward(x),
        }
    }

    /// `module`, every conv block in it with its norm's parameters placed in
    /// `dtype` where they are narrower: the placement under which an f32
    /// island ([`ConvBlock2dConfig::epilogue_dtype`]) casts no parameter per
    /// call. A load's last step, after the policy has placed the model; it
    /// only widens.
    ///
    /// It finds the blocks by type, not by their configs, so a block whose
    /// epilogue computes in its input's dtype gets its norm widened too: that
    /// norm then computes in the wider dtype, rounding once.
    pub fn widen_norms<M: Module>(
        module: M,
        dtype: FloatDType,
    ) -> M {
        /// Widens the floats under a conv block's `norm` field.
        struct WidenNorms {
            dtype: DType,
            depth: usize,
        }

        impl ModuleMapper for WidenNorms {
            fn enter_module(
                &mut self,
                name: &str,
                container_type: &str,
            ) {
                if name == "norm" && container_type == "Struct:ConvBlock2d" {
                    self.depth += 1;
                }
            }

            fn exit_module(
                &mut self,
                name: &str,
                container_type: &str,
            ) {
                if name == "norm" && container_type == "Struct:ConvBlock2d" {
                    self.depth -= 1;
                }
            }

            fn map_float<const D: usize>(
                &mut self,
                param: Param<Tensor<D>>,
            ) -> Param<Tensor<D>> {
                if self.depth == 0 {
                    return param;
                }
                let dtype = self.dtype;
                param.map(|t| {
                    if float_bits(t.dtype()) < float_bits(dtype) {
                        t.cast(dtype)
                    } else {
                        t
                    }
                })
            }
        }

        module.map(&mut WidenNorms {
            dtype: dtype.into(),
            depth: 0,
        })
    }
}

/// A float dtype's bits; 0 for any other.
fn float_bits(dtype: DType) -> usize {
    match dtype {
        DType::F64 => 64,
        DType::F32 | DType::Flex32 => 32,
        DType::F16 | DType::BF16 => 16,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use burn::{
        nn::{
            BatchNormConfig,
            PaddingConfig2d,
        },
        tensor::Distribution,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::norm::BunsenLayerNormConfig,
        errors::testing::ErrorMatcher,
        support::testing::{
            assert_config_eq,
            cpu_device,
            seeded_tensor,
        },
    };

    /// A last-axis norm is refused (it would normalize over the map's width);
    /// its channel form is built, sized to the output channels.
    #[test]
    #[serial]
    fn test_norm_axis() {
        let device = cpu_device();
        let block =
            |norm| ConvBlock2dConfig::new(Conv2dConfig::new([2, 4], [1, 1])).with_norm(Some(norm));
        let result: BunsenResult<ConvBlock2d> = block(BunsenNormalizationConfig::Layer(
            BunsenLayerNormConfig::new(0),
        ))
        .try_init(&device);
        ErrorMatcher::constraint().assert_err(&result);
        let built: ConvBlock2d = block(BunsenNormalizationConfig::ChannelLayer(
            BunsenLayerNormConfig::new(0),
        ))
        .try_init(&device)
        .unwrap();
        assert_eq!(built.norm.unwrap().num_features(), 4);
    }

    /// `match_norm_features` sizes the norm to the conv's output channels, and
    /// the config reports the conv's meta.
    #[test]
    fn test_conv_norm_config() {
        let conv_config = Conv2dConfig::new([2, 4], [3, 3])
            .with_stride([2, 2])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_bias(false);

        let config = ConvBlock2dConfig::new(conv_config)
            .with_norm(Some(BunsenNormalizationConfig::Batch(
                BatchNormConfig::new(0),
            )))
            .match_norm_features();

        assert_eq!(config.norm.as_ref().unwrap().num_features(), 4);
        assert_eq!(config.in_channels(), 2);
        assert_eq!(config.out_channels(), 4);
        assert_eq!(config.groups(), 1);
        assert_eq!(config.stride(), [2, 2]);
    }

    /// `padded` is a bias-free conv at the stride, padded `kernel / 2` on
    /// every side, with no norm and no activation.
    #[test]
    fn test_padded() {
        for (kernel, stride) in [(1, 1), (3, 1), (3, 2), (4, 2), (5, 1)] {
            let pad = kernel / 2;
            assert_config_eq(
                &format!("kernel {kernel}, stride {stride}"),
                &ConvBlock2dConfig::padded([2, 4], kernel, stride),
                &ConvBlock2dConfig::new(
                    Conv2dConfig::new([2, 4], [kernel, kernel])
                        .with_stride([stride, stride])
                        .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
                        .with_bias(false),
                )
                .with_norm(None)
                .with_act(None),
            );
        }
    }

    /// `try_output_resolution` follows true conv arithmetic per dimension
    /// (padding, dilation, stride), and refuses an input too small for the
    /// kernel, naming `input_resolution`.
    #[test]
    fn test_output_resolution() {
        let block = |conv: Conv2dConfig| ConvBlock2dConfig::new(conv);

        // kernel=3, stride=1, dilation=2, "same" padding -> resolution
        // preserved.
        let same = block(
            Conv2dConfig::new([2, 4], [3, 3])
                .with_dilation([2, 2])
                .with_padding(PaddingConfig2d::Explicit(2, 2, 2, 2)),
        );
        assert_eq!(same.try_output_resolution([10, 12]).unwrap(), [10, 12]);

        // Valid padding shrinks by `dilation * (kernel - 1)` = 4 per dim.
        let valid_dilated = block(
            Conv2dConfig::new([2, 4], [3, 3])
                .with_dilation([2, 2])
                .with_padding(PaddingConfig2d::Valid),
        );
        assert_eq!(
            valid_dilated.try_output_resolution([10, 12]).unwrap(),
            [6, 8]
        );

        // With dilation=1, valid padding only shrinks by `kernel - 1` = 2.
        let valid = block(Conv2dConfig::new([2, 4], [3, 3]).with_padding(PaddingConfig2d::Valid));
        assert_eq!(valid.try_output_resolution([10, 12]).unwrap(), [8, 10]);

        // Stride downsamples: kernel=3, stride=2, "same" -> ceil(in/2) per dim.
        let strided = block(
            Conv2dConfig::new([2, 4], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1)),
        );
        assert_eq!(strided.try_output_resolution([10, 12]).unwrap(), [5, 6]);

        // No legal output when the kernel cannot fit.
        let too_big = block(Conv2dConfig::new([2, 4], [5, 5]).with_padding(PaddingConfig2d::Valid));
        ErrorMatcher::constraint()
            .constraint_on("ConvBlock2d", "input_resolution")
            .message_contains("[3, 3] has no legal output resolution")
            .assert_err(&too_big.try_output_resolution([3, 3]));
    }

    /// A dilated, valid-padded block's forward has the resolution
    /// `try_output_resolution` predicts.
    #[test]
    #[serial]
    fn test_dilated_forward_shape() {
        let device = cpu_device().autodiff();

        // Dilated and valid-padded: the output length is the conv's own
        // arithmetic, `(n - dilation * (kernel - 1) - 1) / stride + 1`.
        let config = ConvBlock2dConfig::new(
            Conv2dConfig::new([2, 4], [3, 3])
                .with_dilation([2, 2])
                .with_padding(PaddingConfig2d::Valid)
                .with_bias(false),
        )
        .with_norm(None)
        .with_act(None);

        let layer: ConvBlock2d = config.init(&device);

        let input = seeded_tensor(101, [2, 2, 10, 12], Distribution::Default, &device);
        let output = layer.forward(input);

        assert_eq!(output.dims(), [2, 4, 6, 8]);
        assert_eq!(
            [output.dims()[2], output.dims()[3]],
            layer.try_output_resolution([10, 12]).unwrap()
        );
    }

    /// A block reports its conv's meta; `forward` is conv, norm, then
    /// activation, and `map_forward` applies its hook between the norm and the
    /// activation.
    #[test]
    #[serial]
    fn test_cb() {
        let device = cpu_device().autodiff();

        let config = ConvBlock2dConfig::new(
            Conv2dConfig::new([2, 4], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .with_bias(false),
        )
        .with_norm(Some(BunsenNormalizationConfig::Batch(
            BatchNormConfig::new(0),
        )))
        .with_act(Some(BunsenActivationConfig::Relu));

        let layer: ConvBlock2d = config.init(&device);
        assert_eq!(layer.in_channels(), 2);
        assert_eq!(layer.out_channels(), 4);
        assert_eq!(layer.groups(), 1);
        assert_eq!(layer.stride(), [2, 2]);

        let batch_size = 2;
        let height = 10;
        let width = 10;
        let channels = 2;

        let input = seeded_tensor(
            102,
            [batch_size, channels, height, width],
            Distribution::Default,
            &device,
        );

        {
            let output = layer.forward(input.clone());
            let expected = {
                let x = layer.conv.forward(input.clone());
                let x = layer.norm.as_ref().unwrap().forward(x);
                layer.act.as_ref().unwrap().forward(x)
            };
            output.to_data().assert_eq(&expected.to_data(), true);
        }

        {
            let hook = |x| x * 2.0;

            let output = layer.map_forward(input.clone(), hook);
            let expected = {
                let x = layer.conv.forward(input.clone());
                let x = layer.norm.as_ref().unwrap().forward(x);
                let x = hook(x);
                layer.act.as_ref().unwrap().forward(x)
            };
            output.to_data().assert_eq(&expected.to_data(), true);
        }
    }

    /// A SAME-padded conv's output is `ceil(in / stride)`, whatever the
    /// kernel; one with padding of its own is refused.
    #[test]
    #[serial]
    fn test_same_pad() {
        let same = ConvBlock2dConfig::new(
            Conv2dConfig::new([2, 4], [7, 7])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Valid),
        )
        .with_variant(Conv2dVariantOptions::new().with_same_pad(true));
        assert_eq!(same.try_output_resolution([19, 12]).unwrap(), [10, 6]);
        let device = cpu_device();
        let block: ConvBlock2d = same.init(&device);
        assert_eq!(block.try_output_resolution([19, 12]).unwrap(), [10, 6]);
        let x = seeded_tensor::<4>(103, [1, 2, 19, 12], Distribution::Default, &device);
        assert_eq!(block.forward(x).dims(), [1, 4, 10, 6]);

        let padded = ConvBlock2dConfig::new(
            Conv2dConfig::new([2, 4], [3, 3]).with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1)),
        )
        .with_variant(Conv2dVariantOptions::new().with_same_pad(true));
        ErrorMatcher::constraint()
            .message_contains("a SAME-padded conv pads its input")
            .assert_err(&padded.try_init(&device));
    }

    /// A half-precision block under its f32 island (the default): plain
    /// `forward` normalizes and activates (a batch norm, a `SiLU`) the conv's
    /// output in f32, rounding once; `map_forward` rounds after the norm too,
    /// around its callback. The same values whether the norm's parameters
    /// are placed in f16 or widened to f32 ([`ConvBlock2d::widen_norms`],
    /// which leaves the conv f16); value for value. Without the island, the
    /// ops compute in f16.
    #[test]
    #[serial]
    fn test_half_epilogue_f32_island() {
        use burn::module::RunningState;

        use crate::{
            blocks::{
                activation::BunsenActivationConfig,
                norm::BunsenNormalization,
            },
            burner::{
                dtypes::{
                    DTypeUsage,
                    dtype_usage,
                },
                module::DTypeMapper,
            },
            support::testing::performance_device,
        };
        let device = performance_device();
        if !dtype_usage(&device, DType::F16).contains(DTypeUsage::Arithmetic) {
            return;
        }
        // A batch norm per dtype, never one cloned and mapped: a clone shares
        // its running statistics, which a mapper rewrites in place.
        let norm = |dtype: DType| {
            let param = |seed: u64, make: fn(Tensor<1>) -> Tensor<1>| {
                make(seeded_tensor::<1>(
                    seed,
                    [8],
                    Distribution::Default,
                    &device,
                ))
                .cast(DType::F16)
                .cast(dtype)
            };
            let mut norm = BatchNormConfig::new(8).with_epsilon(1e-3).init(&device);
            norm.gamma = Param::from_tensor(param(1, |t| t + 0.5));
            norm.beta = Param::from_tensor(param(2, |t| t));
            norm.running_mean = RunningState::new(param(3, |t| t));
            norm.running_var = RunningState::new(param(4, |t| t.abs() + 0.1));
            BunsenNormalization::Batch(norm)
        };
        let half_block = |epilogue_dtype: Option<FloatDType>| {
            let block: ConvBlock2d = ConvBlock2dConfig::new(Conv2dConfig::new([4, 8], [3, 3]))
                .with_act(Some(BunsenActivationConfig::Silu))
                .with_epilogue_dtype(epilogue_dtype)
                .init(&device);
            // Seeded conv weights, the same in every block.
            let conv = Conv2d {
                weight: Param::from_tensor(seeded_tensor::<4>(
                    6,
                    [8, 4, 3, 3],
                    Distribution::Default,
                    &device,
                )),
                bias: Some(Param::from_tensor(seeded_tensor::<1>(
                    7,
                    [8],
                    Distribution::Default,
                    &device,
                ))),
                ..block.conv
            };
            ConvBlock2d {
                conv: conv.map(&mut DTypeMapper::new(DType::F16)),
                norm: Some(norm(DType::F16)),
                ..block
            }
        };
        let block = half_block(Some(FloatDType::F32));
        let x =
            seeded_tensor::<4>(5, [2, 4, 7, 6], Distribution::Default, &device).cast(DType::F16);
        let conv = block.variant.forward(&block.conv, x.clone());
        let silu = burn::tensor::activation::silu;

        let normed = norm(DType::F32).forward(conv.clone().cast(DType::F32));
        let plain = silu(normed.clone()).cast(DType::F16);
        let rounded = silu(normed.cast(DType::F16).cast(DType::F32)).cast(DType::F16);

        let got = block.forward(x.clone());
        assert_eq!(got.dtype(), DType::F16);
        assert_eq!(got.into_data(), plain.clone().into_data(), "plain forward");
        assert_eq!(
            block.map_forward(x.clone(), |y| y).into_data(),
            rounded.clone().into_data(),
            "around a callback"
        );

        let widened = ConvBlock2d::widen_norms(half_block(Some(FloatDType::F32)), FloatDType::F32);
        assert_eq!(
            widened.conv.weight.val().dtype(),
            DType::F16,
            "the conv stays"
        );
        let BunsenNormalization::Batch(bn) = widened.norm.as_ref().unwrap() else {
            panic!("a batch norm")
        };
        assert_eq!(bn.gamma.val().dtype(), DType::F32);
        assert_eq!(bn.running_var.value().dtype(), DType::F32);
        assert_eq!(widened.forward(x.clone()).into_data(), plain.into_data());
        assert_eq!(
            widened.map_forward(x.clone(), |y| y).into_data(),
            rounded.into_data()
        );

        let native = half_block(None);
        let expected = silu(norm(DType::F16).forward(conv)).into_data();
        assert_eq!(native.forward(x).into_data(), expected, "no island");
    }
}
