//! One axis' taps of a cubic resize, without antialiasing.

use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

/// Keys' cubic convolution parameter of torch's bicubic `interpolate` and
/// `OpenCV`'s `INTER_CUBIC`; `PIL`'s bicubic (and torch's antialiased one)
/// takes `-0.5`.
pub const TORCH_BICUBIC_A: f64 = -0.75;

/// One axis' cubic taps, sampling `input` points at `output`: for each
/// output index, the four input indices around its source position (clamped
/// to the edges, so an index may repeat) and their weights, which sum to 1.
///
/// Output `i` reads source position `scale * (i + 0.5) - 0.5` (half-pixel
/// centres), through Keys' cubic convolution kernel at
/// [`TORCH_BICUBIC_A`]. A `scale` of `input / output` is a resize to
/// `output` samples: torch's `interpolate(mode="bicubic",
/// align_corners=False)` and `OpenCV`'s `INTER_CUBIC`, neither antialiased;
/// another is torch's sampling with a given scale factor (its `1 /
/// scale_factor`).
///
/// ```rust
/// use bunsen::support::math::bicubic_taps;
///
/// // Doubling 4 samples: output 2 reads position 0.75, between 0 and 1.
/// let taps = bicubic_taps(4, 8, 0.5);
/// let (indices, weights) = taps[2];
/// assert_eq!(indices, [0, 0, 1, 2]);
/// assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
/// ```
///
/// ## Discussion
///
/// torch's `HelperInterpCubic::compute_indices_weights`, with its
/// `guard_index_and_lambda` (the index capped at the last sample, the
/// fraction clamped to `[0, 1]`) and `get_cubic_upsample_coefficients`;
/// `OpenCV`'s `resize` takes the same position, floors it and reads the
/// four taps replicating the border.
///
/// # Panics
///
/// When `input` is 0.
pub fn bicubic_taps(
    input: usize,
    output: usize,
    scale: f64,
) -> Vec<([usize; 4], [f64; 4])> {
    assert!(input > 0, "cubic taps over an empty input");
    let last = input as i64 - 1;
    (0..output)
        .map(|i| {
            let source = scale * (i as f64 + 0.5) - 0.5;
            let index = (source.floor() as i64).min(last);
            let t = (source - index as f64).clamp(0.0, 1.0);
            let indices = [-1, 0, 1, 2].map(|tap| (index + tap).clamp(0, last) as usize);
            (indices, cubic_coefficients(t))
        })
        .collect()
}

/// Keys' cubic convolution coefficients of the four taps around a sample
/// `t` past the second, at [`TORCH_BICUBIC_A`].
fn cubic_coefficients(t: f64) -> [f64; 4] {
    let a = TORCH_BICUBIC_A;
    let near = |x: f64| ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    let far = |x: f64| ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
    [far(t + 1.0), near(t), near(1.0 - t), far(2.0 - t)]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An identity resize reads each sample whole: the kernel is 1 at its
    /// centre and 0 at the other integers.
    #[test]
    fn test_identity() {
        for (i, (indices, weights)) in bicubic_taps(3, 3, 1.0).into_iter().enumerate() {
            let at: f64 = indices
                .iter()
                .zip(weights)
                .filter(|&(&index, _)| index == i)
                .map(|(_, w)| w)
                .sum();
            assert!((at - 1.0).abs() < 1e-12, "{i}: {indices:?} {weights:?}");
        }
    }

    /// Every output's weights sum to 1, up and down, its indices in range.
    #[test]
    fn test_weights_sum_to_one() {
        for (input, output) in [(37, 66), (37, 19), (3, 4), (1, 5), (23, 11)] {
            for (indices, weights) in bicubic_taps(input, output, input as f64 / output as f64) {
                assert!(indices.iter().all(|&i| i < input));
                let sum: f64 = weights.iter().sum();
                assert!((sum - 1.0).abs() < 1e-12, "{input} to {output}: {sum}");
            }
        }
    }

    /// Halfway between two samples the kernel overshoots: the outer taps
    /// weigh `a / 8` each, `(1 - a / 4) / 2` the inner ones.
    #[test]
    fn test_midpoint_coefficients() {
        let [far, near, near2, far2] = cubic_coefficients(0.5);
        assert!((far - TORCH_BICUBIC_A / 8.0).abs() < 1e-15);
        assert!((far2 - far).abs() < 1e-15 && (near2 - near).abs() < 1e-15);
        assert!((near - (1.0 - TORCH_BICUBIC_A / 4.0) / 2.0).abs() < 1e-15);
    }
}
