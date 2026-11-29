//! # Padded splitting.

use alloc::vec::Vec;

use burn::{
    Tensor,
    tensor::AsIndex,
};

/// Splits a tensor along `dim` into chunks of exactly `size`, zero-padding the
/// last one when the axis does not divide evenly.
///
/// [`Tensor::split`] returns a short final chunk; this pads it instead, so
/// every chunk has the same length along `dim` and the results are
/// interchangeable — which is what a model with a fixed input width needs. An
/// axis of length zero yields no chunks at all.
///
/// # Arguments
/// - `input` - the input tensor.
/// - `size` - the chunk length along `dim`.
/// - `dim` - the dim to split; supports negative indexing.
///
/// # Returns
/// - the chunks, in order, each of length `size` along `dim`.
///
/// # Panics
///
/// Panics if `size` is zero.
///
/// # Examples
///
/// ```rust
/// # use bunsen::{
/// #     ops::split::split_padded,
/// #     support::testing::cpu_device,
/// # };
/// # use burn::{
/// #     Tensor,
/// # };
/// # let device = cpu_device();
/// let input = Tensor::<2>::ones([2, 5], &device);
///
/// // A length-5 axis split into chunks of 2 yields 2 + 2 + (1 padded to 2).
/// let chunks = split_padded(input, 2, 1);
/// assert_eq!(chunks.len(), 3);
/// assert_eq!(chunks[2].dims(), [2, 2]);
/// ```
pub fn split_padded<const R: usize, D: AsIndex>(
    input: Tensor<R>,
    size: usize,
    dim: D,
) -> Vec<Tensor<R>> {
    let dim = dim.expect_dim_index(R);
    assert_ne!(size, 0, "split_padded size must be non-zero");

    let device = input.device();

    input
        .split(size, dim)
        .into_iter()
        .map(|chunk| {
            let have = chunk.dims()[dim];
            if have == size {
                chunk
            } else {
                let mut pad = chunk.dims();
                pad[dim] = size - have;
                Tensor::cat(vec![chunk, Tensor::zeros(pad, &device)], dim)
            }
        })
        .collect()
}

/// Splits `dim` into a `[windows, window]` pair of axes, zero-padding the
/// tail when the axis does not divide evenly.
///
/// This is [`split_padded`] kept as a single tensor: rather than a `Vec` of
/// equal chunks, the split axis becomes two axes — the window index at `dim`,
/// the offset within a window at `dim + 1` — and the rank grows by one. Reach
/// for it when the windows are batched through the same op in one call, and
/// for [`split_padded`] when they are consumed one at a time.
///
/// The padding policy is the same: the last window is zero-filled out to
/// `window`, so every window is interchangeable. An axis of length zero yields
/// zero windows.
///
/// # Arguments
/// - `input` - the input tensor.
/// - `window` - the window length along `dim`.
/// - `dim` - the dim to window; supports negative indexing.
///
/// # Returns
/// - the windowed tensor; `dim` counts the windows, and `dim + 1` is `window`
///   wide.
///
/// # Panics
/// Panics if `window` is zero, or if `R2` is not `R + 1`.
///
/// # Examples
/// ```rust
/// # use bunsen::{
/// #     ops::split::window_padded,
/// #     support::testing::cpu_device,
/// # };
/// # use burn::{
/// #     Tensor,
/// # };
/// # let device = cpu_device();
/// let input = Tensor::<2>::ones([2, 5], &device);
///
/// // A length-5 axis windowed by 2 yields 3 windows, the last one padded.
/// let windows: Tensor<3> = window_padded::<2, 3, _>(input, 2, 1);
/// assert_eq!(windows.dims(), [2, 3, 2]);
/// ```
pub fn window_padded<const R: usize, const R2: usize, D: AsIndex>(
    mut input: Tensor<R>,
    window: usize,
    dim: D,
) -> Tensor<R2> {
    let dim = dim.expect_dim_index(R);
    assert_ne!(window, 0, "window_padded window must be non-zero");
    assert_eq!(R2, R + 1, "window_padded output rank must be R + 1");

    let mut len = input.dims()[dim];
    let remainder = len % window;
    if remainder != 0 {
        let extra = window - remainder;
        len += extra;

        let mut padding = [(0, 0); R];
        padding[dim] = (0, extra);
        input = input.pad(padding, 0.0);
    }

    let dims = input.dims();
    let mut shape = [0; R2];
    shape[..dim].copy_from_slice(&dims[..dim]);
    shape[dim] = len / window;
    shape[dim + 1] = window;
    shape[dim + 2..].copy_from_slice(&dims[dim + 1..]);

    input.reshape(shape)
}

#[cfg(test)]
mod tests {
    use burn::{
        prelude::TensorData,
        tensor::Distribution,
    };

    use super::*;
    use crate::support::testing::{
        cpu_device,
        seeded_tensor,
    };

    /// `split_padded` makes every chunk full size, zero-padding the short last
    /// one.
    #[test]
    fn test_split_padded_pads_the_short_chunk() {
        let device = cpu_device();
        let input = Tensor::<2>::from_data([[0., 1., 2., 3., 4.], [5., 6., 7., 8., 9.]], &device);

        let chunks = split_padded(input, 2, 1);
        assert_eq!(chunks.len(), 3);
        for chunk in &chunks {
            assert_eq!(chunk.dims(), [2, 2]);
        }

        chunks[2]
            .to_data()
            .assert_eq(&TensorData::from([[4.0_f32, 0.0], [9.0, 0.0]]), true);
    }

    /// When `size` divides the axis, `split_padded` chunks concatenate back to
    /// the input.
    #[test]
    fn test_split_padded_exact_division_does_not_pad() {
        let device = cpu_device();
        let input = Tensor::<2>::from_data([[0., 1., 2., 3.], [4., 5., 6., 7.]], &device);

        let chunks = split_padded(input.clone(), 2, 1);
        assert_eq!(chunks.len(), 2);
        Tensor::cat(chunks, 1)
            .to_data()
            .assert_eq(&input.to_data(), true);
    }

    /// `split_padded` reads a negative `dim` from the end: `-1` splits like the
    /// last axis.
    #[test]
    fn test_split_padded_accepts_a_negative_dim() {
        let device = cpu_device();
        let input = Tensor::<2>::from_data([[0., 1., 2.], [3., 4., 5.]], &device);

        let by_neg = split_padded(input.clone(), 2, -1);
        let by_pos = split_padded(input, 2, 1);

        assert_eq!(by_neg.len(), by_pos.len());
        for (a, b) in by_neg.into_iter().zip(by_pos) {
            a.to_data().assert_eq(&b.to_data(), true);
        }
    }

    /// `split_padded` over an empty axis yields no chunks.
    #[test]
    fn test_split_padded_empty_axis_yields_nothing() {
        let device = cpu_device();
        let input = Tensor::<2>::zeros([2, 0], &device);
        assert!(split_padded(input, 4, 1).is_empty());
    }

    /// `split_padded` panics on a zero chunk size.
    #[test]
    #[should_panic(expected = "non-zero")]
    fn test_split_padded_rejects_zero_size() {
        let device = cpu_device();
        let input = Tensor::<2>::zeros([2, 4], &device);
        let _ = split_padded(input, 0, 1);
    }

    /// `window_padded` adds a window axis of full windows, zero-padding the
    /// short last one.
    #[test]
    fn test_window_padded_pads_the_short_window() {
        let device = cpu_device();
        let input = Tensor::<2>::from_data([[0., 1., 2., 3., 4.], [5., 6., 7., 8., 9.]], &device);

        let windows = window_padded::<2, 3, _>(input, 2, 1);
        assert_eq!(windows.dims(), [2, 3, 2]);

        windows.to_data().assert_eq(
            &TensorData::from([
                [[0.0_f32, 1.0], [2.0, 3.0], [4.0, 0.0]],
                [[5.0, 6.0], [7.0, 8.0], [9.0, 0.0]],
            ]),
            true,
        );
    }

    /// When `size` divides the axis, `window_padded` is a pure reshape:
    /// flattening the window axes gives back the input.
    #[test]
    fn test_window_padded_exact_division_does_not_pad() {
        let device = cpu_device();
        let input = Tensor::<2>::from_data([[0., 1., 2., 3.], [4., 5., 6., 7.]], &device);

        let windows = window_padded::<2, 3, _>(input.clone(), 2, 1);
        assert_eq!(windows.dims(), [2, 2, 2]);

        // Windowing an evenly-divided axis is a pure reshape.
        windows
            .flatten::<2>(1, 2)
            .to_data()
            .assert_eq(&input.to_data(), true);
    }

    /// The window axis lands at `dim`, and the padding goes there too — not
    /// on whichever axis happens to be last.
    #[test]
    fn test_window_padded_windows_an_interior_dim() {
        let device = cpu_device();
        let input = Tensor::<3>::from_data([[[0., 1.], [2., 3.], [4., 5.]]], &device);

        let windows = window_padded::<3, 4, _>(input, 2, 1);
        assert_eq!(windows.dims(), [1, 2, 2, 2]);

        windows.to_data().assert_eq(
            &TensorData::from([[[[0.0_f32, 1.0], [2.0, 3.0]], [[4.0, 5.0], [0.0, 0.0]]]]),
            true,
        );
    }

    /// `window_padded` reads a negative `dim` from the end: `-1` windows like
    /// the last axis.
    #[test]
    fn test_window_padded_accepts_a_negative_dim() {
        let device = cpu_device();
        let input = Tensor::<2>::from_data([[0., 1., 2.], [3., 4., 5.]], &device);

        let by_neg = window_padded::<2, 3, _>(input.clone(), 2, -1);
        let by_pos = window_padded::<2, 3, _>(input, 2, 1);

        by_neg.to_data().assert_eq(&by_pos.to_data(), true);
    }

    /// `window_padded` over an empty axis yields zero windows of the requested
    /// size.
    #[test]
    fn test_window_padded_empty_axis_yields_no_windows() {
        let device = cpu_device();
        let input = Tensor::<2>::zeros([2, 0], &device);

        let windows = window_padded::<2, 3, _>(input, 4, 1);
        assert_eq!(windows.dims(), [2, 0, 4]);
    }

    /// `window_padded` is `split_padded` stacked along the same dim.
    #[test]
    fn test_window_padded_matches_stacked_split_padded() {
        let device = cpu_device();
        let input = seeded_tensor::<3>(101, [2, 5, 3], Distribution::Default, &device);

        let stacked: Tensor<4> = Tensor::stack(split_padded(input.clone(), 2, 1), 1);

        window_padded::<3, 4, _>(input, 2, 1)
            .to_data()
            .assert_eq(&stacked.to_data(), true);
    }

    /// `window_padded` panics on a zero window size.
    #[test]
    #[should_panic(expected = "non-zero")]
    fn test_window_padded_rejects_zero_window() {
        let device = cpu_device();
        let input = Tensor::<2>::zeros([2, 4], &device);
        let _: Tensor<3> = window_padded(input, 0, 1);
    }

    /// `window_padded` panics when the output rank is not the input rank plus
    /// one.
    #[test]
    #[should_panic(expected = "output rank")]
    fn test_window_padded_rejects_a_bad_output_rank() {
        let device = cpu_device();
        let input = Tensor::<2>::zeros([2, 4], &device);
        let _: Tensor<4> = window_padded::<2, 4, _>(input, 2, 1);
    }
}
