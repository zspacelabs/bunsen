use alloc::vec::Vec;
use core::ops::Range;

use rand::{
    RngExt,
    SeedableRng,
    rngs::StdRng,
};

/// `0..total` cut into pieces of `sizes`, cycled: each a `Range` to slice
/// the input by, the last one what is left. The schedule of a test that
/// streams an input in pieces and checks the result is the one-shot one.
///
/// ```
/// use bunsen::support::testing::piece_ranges;
///
/// let pieces: Vec<_> = piece_ranges(10, &[1, 3]).collect();
/// assert_eq!(pieces, [0..1, 1..4, 4..5, 5..8, 8..9, 9..10]);
/// ```
///
/// # Panics
/// When `sizes` is empty or holds a 0, and there is input to cut.
pub fn piece_ranges(
    total: usize,
    sizes: &[usize],
) -> impl Iterator<Item = Range<usize>> + '_ {
    assert!(
        total == 0 || (!sizes.is_empty() && sizes.iter().all(|&n| n > 0)),
        "pieces of {sizes:?} cannot cut {total}"
    );
    let mut at = 0;
    sizes.iter().cycle().map_while(move |&n| {
        (at < total).then(|| {
            let end = (at + n).min(total);
            let piece = at..end;
            at = end;
            piece
        })
    })
}

/// Piece sizes in `1..=max` that sum to `total`, drawn from a [`StdRng`]
/// seeded with `seed`: an irregular schedule for [`piece_ranges`], the same on
/// every run.
///
/// # Panics
/// When `max` is 0 and `total` is not.
pub fn seeded_piece_sizes(
    seed: u64,
    total: usize,
    max: usize,
) -> Vec<usize> {
    assert!(
        total == 0 || max > 0,
        "pieces of at most 0 cannot cut {total}"
    );
    let mut rng = StdRng::seed_from_u64(seed);
    let mut sizes = Vec::new();
    let mut left = total;
    while left > 0 {
        let n = rng.random_range(1..=max).min(left);
        sizes.push(n);
        left -= n;
    }
    sizes
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pieces cover the input in order, the sizes cycled, the last one
    /// short; nothing to cut is no pieces.
    #[test]
    fn test_piece_ranges() {
        let pieces: Vec<_> = piece_ranges(7, &[3]).collect();
        assert_eq!(pieces, [0..3, 3..6, 6..7]);
        assert_eq!(piece_ranges(0, &[]).count(), 0);
        assert_eq!(piece_ranges(4, &[9]).collect::<Vec<_>>(), [0..4]);
    }

    /// A piece size of 0 panics, naming the sizes and the length.
    #[test]
    #[should_panic(expected = "pieces of [0] cannot cut 4")]
    fn test_piece_ranges_refuses_zero() {
        let _ = piece_ranges(4, &[0]).count();
    }

    /// A seed gives one schedule, in bounds, covering the total.
    #[test]
    fn test_seeded_piece_sizes() {
        let a = seeded_piece_sizes(7, 1_000, 17);
        assert_eq!(a, seeded_piece_sizes(7, 1_000, 17));
        assert_ne!(a, seeded_piece_sizes(8, 1_000, 17));
        assert_eq!(a.iter().sum::<usize>(), 1_000);
        assert!(a.iter().all(|&n| (1..=17).contains(&n)));
        assert!(seeded_piece_sizes(1, 0, 0).is_empty());
    }
}
