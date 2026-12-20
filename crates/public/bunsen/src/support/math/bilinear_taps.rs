//! One axis' taps of a linear resize, without antialiasing.

use alloc::vec::Vec;

/// One axis' linear taps, resizing `input` samples to `output`: for each
/// output index, the two input indices around its source position and the
/// second's weight (0 when the two are one index, at a clamped edge).
///
/// The source position of output index `i` is, as torch's
/// `interpolate(mode="bilinear")` places it:
///
/// - with `align_corners` false (half-pixel centres), `(i + 0.5) · input /
///   output - 0.5`, floored at 0 and clamped to the last index;
/// - with `align_corners` true, `i · (input - 1) / (output - 1)` (0 for an
///   `output` of 1), so the first and last samples of both coincide.
///
/// Positions are computed in `f64`; the weight is rounded to `f32`.
///
/// ```rust
/// use bunsen::support::math::bilinear_taps;
///
/// // Doubling 2 samples, half-pixel: positions -0.25 (floored to 0), 0.25,
/// // 0.75 and 1.25 (clamped to the last).
/// assert_eq!(
///     bilinear_taps(2, 4, false),
///     vec![(0, 1, 0.0), (0, 1, 0.25), (0, 1, 0.75), (1, 1, 0.0)]
/// );
/// // Corner-aligned: positions 0, 1/3, 2/3 and 1.
/// let taps = bilinear_taps(2, 4, true);
/// assert_eq!((taps[0], taps[3]), ((0, 1, 0.0), (1, 1, 0.0)));
/// ```
///
/// # Panics
///
/// When `input` is 0.
pub fn bilinear_taps(
    input: usize,
    output: usize,
    align_corners: bool,
) -> Vec<(usize, usize, f32)> {
    assert!(input > 0, "linear taps over an empty input");
    let last = input - 1;
    (0..output)
        .map(|i| {
            let pos = if align_corners {
                if output > 1 {
                    i as f64 * last as f64 / (output - 1) as f64
                } else {
                    0.0
                }
            } else {
                ((i as f64 + 0.5) * input as f64 / output as f64 - 0.5).max(0.0)
            };
            // `pos` is non-negative: the cast floors it.
            let lo = (pos as usize).min(last);
            let hi = (lo + 1).min(last);
            let weight = if lo == hi {
                0.0
            } else {
                (pos - lo as f64) as f32
            };
            (lo, hi, weight)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    /// An identity resize reads each sample whole, in both alignments.
    #[test]
    fn test_identity() {
        for align_corners in [false, true] {
            assert_eq!(
                bilinear_taps(3, 3, align_corners),
                vec![(0, 1, 0.0), (1, 2, 0.0), (2, 2, 0.0)]
            );
        }
    }

    /// Halving half-pixel reads between pairs; one output corner-aligned
    /// reads the first sample.
    #[test]
    fn test_halving_and_one_output() {
        assert_eq!(bilinear_taps(4, 2, false), vec![(0, 1, 0.5), (2, 3, 0.5)]);
        assert_eq!(bilinear_taps(4, 1, true), vec![(0, 1, 0.0)]);
    }
}
