//! A 2D convolution as one matmul over its input's unfolded windows.

use burn::Tensor;

use crate::contracts::unpack_shape_contract;

/// Whether [`unfold_conv2d`] runs a conv of this geometry: no axis whose
/// kernel and stride are both even.
///
/// Such an axis reads its windows through a cubecl defect: `Tensor::unfold`
/// with an even size and an even step rounds its outer stride down to a whole
/// vector line, so every row after the first reads early when the windows
/// leave a tail (`crates/dev/burn_bug_repro/src/unfold.rs`).
pub fn unfold_conv2d_supports(
    kernel_size: [usize; 2],
    stride: [usize; 2],
) -> bool {
    (0..2).all(|d| kernel_size[d] % 2 == 1 || stride[d] % 2 == 1)
}

/// A conv over `input`, as one matmul of its windows (im2col) against the
/// weight's rows: the windows by `Tensor::unfold`, the sum by the backend's
/// matmul.
///
/// It is the same convolution as burn's `conv2d` with one group and no
/// dilation, summed as the backend's matmul sums: in f32 for a half-precision
/// input on the cubecl backends, where their direct conv kernel sums in the
/// half dtype (`crates/dev/burn_bug_repro/src/half_conv.rs`). The unfolded
/// windows are `k_h · k_w` times the padded input's size in memory.
///
/// # Arguments
///
/// - `input`: `[batch, c_in, height, width]`.
/// - `weight`: `[c_out, c_in, k_h, k_w]`.
/// - `bias`: `[c_out]`, if any.
/// - `stride`: per spatial axis.
/// - `padding`: `[(top, bottom), (left, right)]`, zeros.
///
/// # Returns
///
/// `[batch, c_out, out_height, out_width]`, as `conv2d`.
///
/// # Panics
///
/// - When the kernel does not fit the padded input.
/// - When [`unfold_conv2d_supports`] refuses the geometry.
pub fn unfold_conv2d(
    input: Tensor<4>,
    weight: Tensor<4>,
    bias: Option<Tensor<1>>,
    stride: [usize; 2],
    padding: [(usize, usize); 2],
) -> Tensor<4> {
    let [batch, c_in, height, width] =
        unpack_shape_contract!(["batch", "c_in", "height", "width"], &input.dims());
    let [c_out, k_h, k_w] = unpack_shape_contract!(
        ["c_out", "c_in", "k_h", "k_w"],
        &weight.dims(),
        &["c_out", "k_h", "k_w"],
        &[("c_in", c_in)]
    );
    assert!(
        unfold_conv2d_supports([k_h, k_w], stride),
        "unfold_conv2d: a {k_h} x {k_w} kernel at stride {stride:?} has an axis with both even, \
         which cubecl's `unfold` reads wrongly"
    );
    let [(top, bottom), (left, right)] = padding;
    let (padded_h, padded_w) = (height + top + bottom, width + left + right);
    assert!(
        k_h <= padded_h && k_w <= padded_w,
        "unfold_conv2d: a {k_h} x {k_w} kernel does not fit a {padded_h} x {padded_w} padded input"
    );
    let input = match top + bottom + left + right {
        0 => input,
        _ => input.pad((left, right, top, bottom), 0.0),
    };

    // `[batch, c_in, rows, cols, k_h, k_w]`.
    let windows = input
        .unfold::<5, usize>(2, k_h, stride[0])
        .unfold::<6, usize>(3, k_w, stride[1]);
    let [_, _, rows, cols, _, _] = windows.dims();
    let patch = c_in * k_h * k_w;
    let y = windows
        .permute([0, 2, 3, 1, 4, 5])
        .reshape([batch * rows * cols, patch])
        .matmul(weight.reshape([c_out, patch]).transpose());
    let y = match bias {
        Some(bias) => y + bias.unsqueeze::<2>(),
        None => y,
    };
    y.reshape([batch, rows, cols, c_out]).permute([0, 3, 1, 2])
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

    use super::*;
    use crate::support::testing::{
        assert_tensors_close,
        cpu_device,
        seeded_tensor,
    };

    /// Over kernels, strides, asymmetric paddings and odd sizes, with and
    /// without a bias: burn's conv.
    #[test]
    fn test_unfold_conv2d_is_the_conv() {
        let device = cpu_device();
        for (seed, (kernel, stride, (top, left, bottom, right), bias, [height, width])) in [
            ([1, 1], [1, 1], (0, 0, 0, 0), true, [5, 7]),
            ([3, 3], [1, 1], (1, 1, 1, 1), false, [9, 6]),
            ([3, 3], [2, 2], (1, 1, 1, 1), true, [9, 8]),
            ([3, 5], [1, 2], (0, 2, 1, 1), true, [7, 11]),
            ([7, 7], [2, 2], (3, 3, 3, 3), false, [15, 13]),
            ([2, 2], [1, 1], (0, 0, 1, 1), true, [6, 5]),
        ]
        .into_iter()
        .enumerate()
        {
            let conv = Conv2dConfig::new([3, 5], kernel)
                .with_stride(stride)
                .with_padding(PaddingConfig2d::Explicit(top, left, bottom, right))
                .with_bias(bias)
                .init(&device);
            let x = seeded_tensor::<4>(
                seed as u64,
                [2, 3, height, width],
                Distribution::Default,
                &device,
            );
            let expected = conv.forward(x.clone());
            let got = unfold_conv2d(
                x,
                conv.weight.val(),
                conv.bias.as_ref().map(|b| b.val()),
                stride,
                [(top, bottom), (left, right)],
            );
            assert_eq!(got.dims(), expected.dims(), "kernel {kernel:?}");
            assert_tensors_close(&got, &expected, Tolerance::default());
        }
    }

    #[test]
    fn test_unfold_conv2d_supports() {
        assert!(unfold_conv2d_supports([3, 3], [2, 2]));
        assert!(unfold_conv2d_supports([2, 2], [1, 1]));
        assert!(unfold_conv2d_supports([4, 3], [3, 2]));
        assert!(!unfold_conv2d_supports([2, 2], [2, 2]));
        assert!(!unfold_conv2d_supports([3, 4], [1, 2]));
    }

    #[test]
    #[should_panic(expected = "both even")]
    fn test_unfold_conv2d_refuses_even_kernel_at_even_stride() {
        let device = cpu_device();
        let x = seeded_tensor::<4>(1, [1, 1, 8, 8], Distribution::Default, &device);
        let w = seeded_tensor::<4>(2, [1, 1, 2, 2], Distribution::Default, &device);
        unfold_conv2d(x, w, None, [2, 2], [(0, 0), (0, 0)]);
    }
}
