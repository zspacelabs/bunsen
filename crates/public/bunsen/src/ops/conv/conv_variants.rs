//! Conv variants: SAME padding and weight standardization.

use alloc::format;

use burn::{
    config::Config,
    nn::{
        PaddingConfig2d,
        conv::Conv2d,
    },
    prelude::Tensor,
    tensor::{
        DType,
        module::conv2d,
        ops::ConvOptions,
    },
};

use super::{
    get_same_padding,
    pad_same,
    standardized_conv_weight,
    unfold_conv2d,
    unfold_conv2d_supports,
    weight_standardized_conv2d,
};
use crate::{
    burner::device::is_cubecl_device,
    errors::{
        BunsenResult,
        ConstraintError,
    },
};

/// timm's conv variants, as one value: how a conv's input is padded and
/// its weight standardized.
///
/// - `same_pad`: the input padded with zeros first, TensorFlow's "SAME" from
///   its own size ([`pad_same`]; timm's `Conv2dSame`), the conv itself unpadded
///   (`Valid`);
/// - `weight_std`: the conv's weight standardized by this `eps`
///   ([`weight_standardized_conv2d`]; timm's `StdConv2d`).
///
/// Both together are timm's `StdConv2dSame`; neither, a plain conv. A
/// config embeds it; a module holds it as `#[module(skip)]`.
#[derive(Config, Debug, Copy, PartialEq)]
pub struct Conv2dVariantOptions {
    /// Weight standardization of the conv, by this `eps`; none when `None`.
    #[config(default = "None")]
    pub weight_std: Option<f64>,

    /// Whether the input is SAME-padded from its own size before the conv,
    /// which is then unpadded (`Valid`): timm's `Conv2dSame`, the odd pixel
    /// bottom-right.
    #[config(default = false)]
    pub same_pad: bool,
}

impl Conv2dVariantOptions {
    /// Checks the variant against the conv's own `padding`: a SAME-padded
    /// conv pads its input, so its own padding is `Valid`.
    ///
    /// # Errors
    ///
    /// A [`ConstraintError`] on `owner`'s `conv.padding` otherwise.
    pub fn try_check(
        &self,
        owner: &'static str,
        padding: &PaddingConfig2d,
    ) -> BunsenResult<()> {
        if self.same_pad && !matches!(padding, PaddingConfig2d::Valid) {
            return Err(ConstraintError::custom(
                owner,
                "conv.padding",
                format!(
                    "a SAME-padded conv pads its input, so its own padding is Valid, not {padding:?}"
                ),
            )
            .into());
        }
        Ok(())
    }

    /// The total padding, per spatial axis, the variant adds to an input of
    /// `input_resolution` before a conv of this geometry; `None` when it adds
    /// none.
    pub fn same_padding(
        &self,
        input_resolution: [usize; 2],
        kernel_size: [usize; 2],
        stride: [usize; 2],
        dilation: [usize; 2],
    ) -> Option<[usize; 2]> {
        self.same_pad.then(|| {
            [0, 1].map(|d| {
                get_same_padding(input_resolution[d], kernel_size[d], stride[d], dilation[d])
            })
        })
    }

    /// `conv`'s forward over `input` under the variant.
    ///
    /// A half-precision (f16, bf16) input on a cubecl device sums in f32,
    /// as the cubecl backends' direct conv kernel, which sums in the half
    /// dtype (`crates/dev/burn_bug_repro/src/half_conv.rs`), would not:
    /// - a conv of one group, no dilation, explicit (or no) padding and a
    ///   geometry [`unfold_conv2d_supports`] runs as [`unfold_conv2d`], whose
    ///   matmul sums in f32;
    /// - a grouped conv (a depthwise one, say) runs in f32 (a standardized
    ///   weight standardized in f32), its result cast back to the input's
    ///   dtype. Its sums are short (`in_channels / groups · k_h · k_w`
    ///   products), so the f32 costs little.
    ///
    /// Any other conv runs as burn's.
    ///
    /// # Arguments
    ///
    /// - `conv`: the conv; unpadded (`Valid`) under `same_pad`.
    /// - `input`: `[batch, in_channels, height, width]`.
    ///
    /// # Returns
    ///
    /// `[batch, out_channels, out_height, out_width]`; under `same_pad`,
    /// `ceil(height / stride)` by `ceil(width / stride)`.
    pub fn forward(
        &self,
        conv: &Conv2d,
        input: Tensor<4>,
    ) -> Tensor<4> {
        let input = match self.same_pad {
            true => pad_same(input, conv.kernel_size, conv.stride, conv.dilation, 0.0),
            false => input,
        };
        if let Some(padding) = unfold_padding(conv, &input) {
            let weight = match self.weight_std {
                Some(eps) => standardized_conv_weight(conv.weight.val(), eps),
                None => conv.weight.val(),
            };
            let bias = conv.bias.as_ref().map(|bias| bias.val());
            return unfold_conv2d(input, weight, bias, conv.stride, padding);
        }
        if let Some(padding) = grouped_f32_padding(conv, &input) {
            let dtype = input.dtype();
            let weight = conv.weight.val().cast(DType::F32);
            let weight = match self.weight_std {
                Some(eps) => standardized_conv_weight(weight, eps),
                None => weight,
            };
            return conv2d(
                input.cast(DType::F32),
                weight,
                conv.bias.as_ref().map(|bias| bias.val().cast(DType::F32)),
                ConvOptions::new_with_padding(conv.stride, padding, conv.dilation, conv.groups),
            )
            .cast(dtype);
        }
        match self.weight_std {
            Some(eps) => weight_standardized_conv2d(conv, input, eps),
            None => conv.forward(input),
        }
    }
}

/// The `[(top, bottom), (left, right)]` padding [`unfold_conv2d`] takes for
/// `conv` over `input`, when [`Conv2dVariantOptions::forward`] runs it so: a
/// half-precision input on a cubecl device, one group, no dilation, explicit
/// (or no) padding, and a geometry [`unfold_conv2d_supports`]; `None`
/// otherwise.
fn unfold_padding(
    conv: &Conv2d,
    input: &Tensor<4>,
) -> Option<[(usize, usize); 2]> {
    let padding = match conv.padding {
        PaddingConfig2d::Explicit(top, left, bottom, right) => [(top, bottom), (left, right)],
        PaddingConfig2d::Valid => [(0, 0), (0, 0)],
        PaddingConfig2d::Same => return None,
    };
    let runs = matches!(input.dtype(), DType::F16 | DType::BF16)
        && conv.groups == 1
        && conv.dilation == [1, 1]
        && unfold_conv2d_supports(conv.kernel_size, conv.stride)
        && is_cubecl_device(&input.device());
    runs.then_some(padding)
}

/// The `[(top, bottom), (left, right)]` padding of a grouped `conv` that
/// [`Conv2dVariantOptions::forward`] runs in f32: a half-precision input on a
/// cubecl device, more than one group, explicit (or no) padding; `None`
/// otherwise.
fn grouped_f32_padding(
    conv: &Conv2d,
    input: &Tensor<4>,
) -> Option<[(usize, usize); 2]> {
    let padding = match conv.padding {
        PaddingConfig2d::Explicit(top, left, bottom, right) => [(top, bottom), (left, right)],
        PaddingConfig2d::Valid => [(0, 0), (0, 0)],
        PaddingConfig2d::Same => return None,
    };
    let runs = matches!(input.dtype(), DType::F16 | DType::BF16)
        && conv.groups > 1
        && is_cubecl_device(&input.device());
    runs.then_some(padding)
}

#[cfg(test)]
mod tests {
    use burn::{
        nn::{
            PaddingConfig2d,
            conv::Conv2dConfig,
        },
        tensor::{
            Distribution,
            Tolerance,
        },
    };
    use serial_test::serial;

    use super::*;
    use crate::support::testing::{
        cpu_device,
        seeded_tensor,
    };

    /// A SAME-padded stride-2 `3x3` conv over an even side pads only the
    /// bottom and right: it is the unpadded conv over the input with a zero
    /// row and column appended.
    #[test]
    #[serial]
    fn test_same_pad_is_bottom_right_on_even_sides() {
        let device = cpu_device();
        let conv = Conv2dConfig::new([2, 3], [3, 3])
            .with_stride([2, 2])
            .with_padding(PaddingConfig2d::Valid)
            .init(&device);
        let x = seeded_tensor::<4>(101, [1, 2, 8, 6], Distribution::Default, &device);
        let ours = Conv2dVariantOptions::new()
            .with_weight_std(None)
            .with_same_pad(true)
            .forward(&conv, x.clone());
        assert_eq!(ours.dims(), [1, 3, 4, 3]);
        let expected = conv.forward(x.pad((0, 1, 0, 1), 0.0));
        ours.into_data()
            .assert_approx_eq::<f32>(&expected.into_data(), Tolerance::rel_abs(1e-5, 1e-5));
    }

    /// With neither variant, the conv's own forward.
    #[test]
    #[serial]
    fn test_no_variant_is_the_conv() {
        let device = cpu_device();
        let conv = Conv2dConfig::new([2, 3], [3, 3])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .init(&device);
        let x = seeded_tensor::<4>(102, [1, 2, 5, 5], Distribution::Default, &device);
        Conv2dVariantOptions::new()
            .with_weight_std(None)
            .with_same_pad(false)
            .forward(&conv, x.clone())
            .into_data()
            .assert_eq(&conv.forward(x).into_data(), true);
    }

    /// Both: the standardized conv over the SAME-padded input.
    #[test]
    #[serial]
    fn test_std_conv_same() {
        let device = cpu_device();
        let conv = Conv2dConfig::new([2, 3], [7, 7])
            .with_stride([2, 2])
            .with_padding(PaddingConfig2d::Valid)
            .with_bias(false)
            .init(&device);
        let x = seeded_tensor::<4>(103, [1, 2, 12, 12], Distribution::Default, &device);
        let ours = Conv2dVariantOptions::new()
            .with_weight_std(Some(1e-8))
            .with_same_pad(true)
            .forward(&conv, x.clone());
        assert_eq!(ours.dims(), [1, 3, 6, 6]);
        // `get_same_padding(12, 7, 2, 1)` is 5: 2 before, 3 after.
        let expected = weight_standardized_conv2d(&conv, x.pad((2, 3, 2, 3), 0.0), 1e-8);
        ours.into_data()
            .assert_approx_eq::<f32>(&expected.into_data(), Tolerance::rel_abs(1e-5, 1e-5));
    }

    /// On a cubecl device that computes in f16, an f16 conv (here 2304 terms
    /// per output) sums in f32: its error from f32, on the same f16-rounded
    /// operands, is the matmul's (about 2e-4), not the direct conv kernel's
    /// (about 6e-3). Weight standardization runs on the same path.
    #[test]
    #[serial]
    fn test_half_conv_sums_in_f32_on_cubecl() {
        use crate::{
            burner::dtypes::{
                DTypeUsage,
                dtype_usage,
            },
            support::testing::performance_device,
        };
        let device = performance_device();
        if !is_cubecl_device(&device)
            || !dtype_usage(&device, DType::F16).contains(DTypeUsage::Arithmetic)
        {
            return;
        }
        let conv = Conv2dConfig::new([256, 64], [3, 3])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .init(&device);
        let conv = Conv2d {
            weight: conv.weight.map(|w| w.cast(DType::F16).cast(DType::F32)),
            ..conv
        };
        let x = seeded_tensor::<4>(104, [2, 256, 12, 12], Distribution::Default, &device)
            .cast(DType::F16)
            .cast(DType::F32);
        let half = {
            use burn::module::Module;
            conv.clone()
                .map(&mut crate::burner::module::DTypeMapper::new(DType::F16))
        };
        for weight_std in [None, Some(1e-6)] {
            let variant = Conv2dVariantOptions::new().with_weight_std(weight_std);
            let expected = variant.forward(&conv, x.clone());
            let got = variant.forward(&half, x.clone().cast(DType::F16));
            assert_eq!(got.dtype(), DType::F16);
            let error = (got.cast(DType::F32) - expected.clone())
                .abs()
                .mean()
                .into_scalar::<f32>()
                / expected.abs().mean().into_scalar::<f32>();
            assert!(
                error < 1e-3,
                "weight_std {weight_std:?}: relative error {error:.2e}"
            );
        }
    }

    /// On a cubecl device that computes in f16, a grouped f16 conv (a
    /// depthwise one, and one of 4 groups) computes in f32: its result is the
    /// f32 conv of the same f16-rounded operands, rounded to f16, value for
    /// value. Weight standardization runs on the same path.
    #[test]
    #[serial]
    fn test_half_grouped_conv_computes_in_f32_on_cubecl() {
        use crate::{
            burner::dtypes::{
                DTypeUsage,
                dtype_usage,
            },
            support::testing::performance_device,
        };
        let device = performance_device();
        if !is_cubecl_device(&device)
            || !dtype_usage(&device, DType::F16).contains(DTypeUsage::Arithmetic)
        {
            return;
        }
        for (channels, groups) in [([64, 64], 64), ([64, 32], 4)] {
            let conv = Conv2dConfig::new(channels, [3, 3])
                .with_groups(groups)
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(&device);
            let conv = Conv2d {
                weight: conv.weight.map(|w| w.cast(DType::F16).cast(DType::F32)),
                bias: conv
                    .bias
                    .map(|b| b.map(|b| b.cast(DType::F16).cast(DType::F32))),
                ..conv
            };
            let x = seeded_tensor::<4>(105, [2, 64, 12, 10], Distribution::Default, &device)
                .cast(DType::F16)
                .cast(DType::F32);
            let half = {
                use burn::module::Module;
                conv.clone()
                    .map(&mut crate::burner::module::DTypeMapper::new(DType::F16))
            };
            for weight_std in [None, Some(1e-6)] {
                let variant = Conv2dVariantOptions::new().with_weight_std(weight_std);
                let expected = variant.forward(&conv, x.clone()).cast(DType::F16);
                let got = variant.forward(&half, x.clone().cast(DType::F16));
                assert_eq!(got.dtype(), DType::F16);
                assert_eq!(
                    got.into_data(),
                    expected.into_data(),
                    "groups {groups}, weight_std {weight_std:?}"
                );
            }
        }
    }
}
