//! The vocoder's names and MLX layouts.

use crate::burner::module::{
    Rekey,
    TensorLoadTransform,
};

/// The vocoder file's input pointwise convolution's weight, `[V, 1, L]`: its
/// first axis is the vocoder's width, which Caramel-2's `config.json` does
/// not state.
pub const CARAMEL_VOCODER_WIDTH_TENSOR: &str = "in1.w";

/// A convolution's weight, stored as MLX's `[O, K, I/g]`, loaded as burn's
/// `[O, I/g, K]`.
fn conv_weight() -> TensorLoadTransform {
    TensorLoadTransform::permute([0, 2, 1])
}

/// The names of Caramel-2's `vocoder.safetensors`, in MLX's layouts, onto a
/// [`DacDecoder`](crate::blocks::signals::DacDecoder)'s record paths
/// (as [`VoxCpmVocoderConfig`](crate::kits::speech::tts::voxcpm::blocks::VoxCpmVocoderConfig)
/// builds it):
///
/// - the input, `in0` (depthwise) and `in1` (pointwise), to `input` and
///   `input_pointwise`;
/// - each block `b{i}`, to `blocks.{i}`: `sr_scale` and `sr_bias` (the folded
///   sample-rate condition) to `input_affine.{scale,bias}`, `up_a` to
///   `act.alpha`, `up_w` and `up_b` to `upsample`; each residual unit
///   `b{i}.r{j}`, to `residuals.{j}`: `a0` to `act1.alpha`, `w1` and `b1` to
///   `conv1`, `a2` to `act2.alpha`, `w3` and `b3` to `conv2`;
/// - the output, `out.a` to `output_act.alpha`, `out.w` and `out.b` to
///   `output`.
///
/// Each `w` and `b` is a convolution's weight and bias. A convolution's
/// weight is stored `[O, K, I/g]` and loads as `[O, I/g, K]`; the
/// upsampler's transposed one is stored `[O, K, I]` and loads as `[I, O,
/// K]`; a Snake's frequencies and the affine's scale and bias are stored `[1,
/// 1, C]` and load as `[C]`. Anything else is dropped.
pub fn caramel_vocoder_rekey() -> Rekey {
    let conv = || {
        Rekey::drop_rest()
            .exact("w", "conv.weight")
            .exact("b", "conv.bias")
            .transform("conv.weight", conv_weight())
    };
    let unit = Rekey::drop_rest()
        .exact("a0", "act1.alpha")
        .exact("w1", "conv1.conv.weight")
        .exact("b1", "conv1.conv.bias")
        .exact("a2", "act2.alpha")
        .exact("w3", "conv2.conv.weight")
        .exact("b3", "conv2.conv.bias")
        .transform("act1.alpha", TensorLoadTransform::flatten())
        .transform("act2.alpha", TensorLoadTransform::flatten())
        .transform("conv1.conv.weight", conv_weight())
        .transform("conv2.conv.weight", conv_weight());
    let block = Rekey::drop_rest()
        .exact("sr_scale", "input_affine.scale")
        .exact("sr_bias", "input_affine.bias")
        .exact("up_a", "act.alpha")
        .exact("up_w", "upsample.conv.weight")
        .exact("up_b", "upsample.conv.bias")
        .mount_indexed("r", "residuals.", unit)
        .transform("input_affine.scale", TensorLoadTransform::flatten())
        .transform("input_affine.bias", TensorLoadTransform::flatten())
        .transform("act.alpha", TensorLoadTransform::flatten())
        .transform(
            "upsample.conv.weight",
            TensorLoadTransform::permute([2, 0, 1]),
        );
    Rekey::drop_rest()
        .mount("in0.", "input.", conv())
        .mount("in1.", "input_pointwise.", conv())
        .mount_indexed("b", "blocks.", block)
        .exact("out.a", "output_act.alpha")
        .exact("out.w", "output.conv.weight")
        .exact("out.b", "output.conv.bias")
        .transform("output_act.alpha", TensorLoadTransform::flatten())
        .transform("output.conv.weight", conv_weight())
}

#[cfg(test)]
mod tests {
    use alloc::{
        string::String,
        vec::Vec,
    };

    use super::*;
    use crate::burner::module::testing::assert_rekeys;

    /// Every kind of name the map takes, with the layout change each loads
    /// through, and names it drops.
    #[test]
    fn test_vocoder_rekey() {
        let rekey = caramel_vocoder_rekey();
        let table = [
            ("in0.w", Some(("input.conv.weight", "permute([0, 2, 1])"))),
            ("in0.b", Some(("input.conv.bias", ""))),
            (
                "in1.w",
                Some(("input_pointwise.conv.weight", "permute([0, 2, 1])")),
            ),
            ("in1.b", Some(("input_pointwise.conv.bias", ""))),
            (
                "b0.sr_scale",
                Some(("blocks.0.input_affine.scale", "flatten")),
            ),
            (
                "b3.sr_bias",
                Some(("blocks.3.input_affine.bias", "flatten")),
            ),
            ("b1.up_a", Some(("blocks.1.act.alpha", "flatten"))),
            (
                "b5.up_w",
                Some(("blocks.5.upsample.conv.weight", "permute([2, 0, 1])")),
            ),
            ("b5.up_b", Some(("blocks.5.upsample.conv.bias", ""))),
            (
                "b2.r0.a0",
                Some(("blocks.2.residuals.0.act1.alpha", "flatten")),
            ),
            (
                "b2.r1.w1",
                Some((
                    "blocks.2.residuals.1.conv1.conv.weight",
                    "permute([0, 2, 1])",
                )),
            ),
            (
                "b2.r1.b1",
                Some(("blocks.2.residuals.1.conv1.conv.bias", "")),
            ),
            (
                "b0.r2.a2",
                Some(("blocks.0.residuals.2.act2.alpha", "flatten")),
            ),
            (
                "b0.r2.w3",
                Some((
                    "blocks.0.residuals.2.conv2.conv.weight",
                    "permute([0, 2, 1])",
                )),
            ),
            (
                "b0.r2.b3",
                Some(("blocks.0.residuals.2.conv2.conv.bias", "")),
            ),
            ("out.a", Some(("output_act.alpha", "flatten"))),
            ("out.w", Some(("output.conv.weight", "permute([0, 2, 1])"))),
            ("out.b", Some(("output.conv.bias", ""))),
            ("in2.w", None),
            ("b0.noise.w", None),
            ("b0.r0.a1", None),
            ("out.g", None),
        ];
        assert_rekeys(
            &rekey,
            table
                .iter()
                .map(|(from, to)| (*from, to.map(|(path, _)| path))),
        );
        for (from, to) in table {
            if let Some((_, transform)) = to {
                let names: Vec<String> = rekey.target(from).unwrap().transform_names;
                let want: Vec<&str> = [transform].into_iter().filter(|t| !t.is_empty()).collect();
                assert_eq!(names, want, "{from}");
            }
        }
    }
}
