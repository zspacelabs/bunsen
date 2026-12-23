//! numpy's float reductions and rounding, in its order of operations.

// `std` has these float methods inherently; `core` has them through `Float`.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

/// The elements numpy's reduction hands its inner loop at a time (its
/// default buffer size).
const NUMPY_REDUCE_CHUNK: usize = 8192;

/// The block below which numpy's pairwise sum adds with eight accumulators.
const NUMPY_PAIRWISE_BLOCK: usize = 128;

/// `numpy.sum(values)` for `float64`: the sum of each 8192-element chunk by
/// numpy's pairwise summation, the chunks added in turn to zero.
pub(super) fn numpy_sum(values: &[f64]) -> f64 {
    values
        .chunks(NUMPY_REDUCE_CHUNK)
        .fold(0.0, |total, chunk| total + pairwise_sum(chunk))
}

/// numpy's `pairwise_sum`: under 8 elements a running sum from zero; up to
/// 128, eight interleaved accumulators added as a tree, then the remainder;
/// above, the halves (the first a multiple of 8) summed apart.
fn pairwise_sum(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 8 {
        values.iter().fold(0.0, |total, &v| total + v)
    } else if n <= NUMPY_PAIRWISE_BLOCK {
        let mut r = [0.0f64; 8];
        r.copy_from_slice(&values[..8]);
        let whole = n - n % 8;
        for block in values[8..whole].as_chunks::<8>().0 {
            for (acc, &v) in r.iter_mut().zip(block) {
                *acc += v;
            }
        }
        let mut total = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &v in &values[whole..] {
            total += v;
        }
        total
    } else {
        let half = n / 2;
        let half = half - half % 8;
        pairwise_sum(&values[..half]) + pairwise_sum(&values[half..])
    }
}

/// `numpy.round(x)`: to the nearest integer, ties to even.
pub(super) fn round_half_even(x: f64) -> f64 {
    let floor = x.floor();
    let fraction = x - floor;
    let up = fraction > 0.5 || (fraction == 0.5 && floor % 2.0 != 0.0);
    if up { floor + 1.0 } else { floor }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;

    /// Below the pairwise threshold the sum is a running sum; every path
    /// sums small integers exactly.
    #[test]
    fn test_numpy_sum_exact_on_integers() {
        for n in [0usize, 1, 7, 8, 9, 127, 128, 129, 1000, 8192, 8193, 20000] {
            let values: Vec<f64> = (0..n).map(|i| (i % 17) as f64).collect();
            let expected: f64 = (0..n).map(|i| (i % 17) as f64).sum();
            assert_eq!(numpy_sum(&values), expected, "{n}");
        }
    }

    /// The pairwise tree differs from a running sum where rounding shows:
    /// one large value and many small ones.
    #[test]
    fn test_pairwise_order() {
        let mut values = alloc::vec![1e-16f64; 16];
        values[0] = 1.0;
        let running = values.iter().fold(0.0, |t, &v| t + v);
        assert_eq!(running, 1.0);
        // Eight accumulators: seven of them gather 2e-16 each before meeting
        // 1.0.
        assert!(numpy_sum(&values) > 1.0);
    }

    /// Ties go to the even neighbour, as `numpy.round` does.
    #[test]
    fn test_round_half_even() {
        for (x, expected) in [
            (0.5, 0.0),
            (1.5, 2.0),
            (2.5, 2.0),
            (-0.5, -0.0),
            (-1.5, -2.0),
            (0.7, 1.0),
            (2.49, 2.0),
            (-2.7, -3.0),
        ] {
            assert_eq!(round_half_even(x), expected, "{x}");
        }
    }
}
