//! A patch convolution as one matmul.

use burn::{
    Tensor,
    tensor::s,
};

use crate::contracts::unpack_shape_contract;

/// A [`Conv2d`](burn::nn::conv::Conv2d) whose stride is its kernel, without
/// padding, dilation or groups (a patch embedding), as one matmul: the input
/// cut into its whole `kernel` patches (the pixels past the last whole patch
/// dropped, as the conv drops them), each patch's `c_in · k_h · k_w` values
/// against the weight's rows.
///
/// The same result as the conv's, channels last; and as exact as the
/// backend's matmul, where a conv kernel may not be (on CUDA, burn's bf16
/// `Conv2d` is about ten times bf16's rounding off, its matmul at it).
///
/// # Arguments
/// - `input`: `[batch, c_in, height, width]`.
/// - `weight`: the conv's, `[c_out, c_in, k_h, k_w]`.
/// - `bias`: the conv's, `[c_out]`, if it has one.
///
/// # Returns
/// - `[batch, height / k_h, width / k_w, c_out]`: each patch's output, the
///   patches row by row.
pub fn patch_conv2d(
    input: Tensor<4>,
    weight: Tensor<4>,
    bias: Option<Tensor<1>>,
) -> Tensor<4> {
    let [batch, c_in, height, width] =
        unpack_shape_contract!(["batch", "c_in", "height", "width"], &input.dims());
    let [c_out, k_h, k_w] = unpack_shape_contract!(
        ["c_out", "c_in", "k_h", "k_w"],
        &weight.dims(),
        &["c_out", "k_h", "k_w"],
        &[("c_in", c_in)]
    );
    let (rows, cols) = (height / k_h, width / k_w);
    assert!(
        rows > 0 && cols > 0,
        "a {height} x {width} input holds no {k_h} x {k_w} patch"
    );
    let patch = c_in * k_h * k_w;
    let patches = input
        .slice(s![.., .., ..rows * k_h, ..cols * k_w])
        .reshape([batch, c_in, rows, k_h, cols, k_w])
        .permute([0, 2, 4, 1, 3, 5])
        .reshape([batch * rows * cols, patch]);
    let y = patches.matmul(weight.reshape([c_out, patch]).transpose());
    let y = match bias {
        Some(bias) => y + bias.unsqueeze::<2>(),
        None => y,
    };
    y.reshape([batch, rows, cols, c_out])
}

#[cfg(test)]
mod tests {
    use burn::{
        nn::conv::Conv2dConfig,
        tensor::{
            Distribution,
            Tolerance,
        },
    };

    use super::*;
    use crate::support::testing::{
        assert_tensors_close,
        cpu_device,
        seeded_tensor,
    };

    /// The conv's result, channels last: with and without a bias, square and
    /// oblong patches, and a remainder the conv drops.
    #[test]
    fn test_patch_conv2d_is_the_conv() {
        let device = cpu_device();
        for (kernel, bias, [height, width]) in [([4, 4], true, [12, 16]), ([2, 3], false, [7, 11])]
        {
            let conv = Conv2dConfig::new([3, 5], kernel)
                .with_stride(kernel)
                .with_bias(bias)
                .init(&device);
            let x = seeded_tensor::<4>(1, [2, 3, height, width], Distribution::Default, &device);
            let expected = conv.forward(x.clone()).permute([0, 2, 3, 1]);
            let got = patch_conv2d(x, conv.weight.val(), conv.bias.as_ref().map(|b| b.val()));
            assert_eq!(got.dims(), expected.dims());
            assert_tensors_close(&got, &expected, Tolerance::default());
        }
    }
}
