//! What the families' map checks share: the grid of source pixels their
//! fixtures sample, and a check's account of its two comparisons.

use validation_support::photos::Comparison;

/// The side of the grid of source pixels a fixture samples.
pub const GRID: usize = 32;

/// The grid's positions along a side of `side` pixels: `(i · (side - 1) +
/// 15) / 31` for `i` in `0..32`, the corners included (the fixtures').
pub fn grid(side: usize) -> Vec<usize> {
    (0..GRID)
        .map(|i| (i * (side - 1) + (GRID - 1) / 2) / (GRID - 1))
        .collect()
}

/// The worse of a check's two comparisons, its statistics (named by
/// `statistics`) and its values (each named `values` and its index): a
/// readable account of it, how far off it is, and the misses of both.
/// Statistics of several frames, `statistics` each in turn, are named with
/// their frame's index.
pub fn worse(
    stats: Comparison,
    statistics: &[&str],
    values: Comparison,
    name: &str,
) -> (String, f32, usize) {
    let (which, c) = if stats.worst >= values.worst {
        let (frame, at) = (stats.at / statistics.len(), stats.at % statistics.len());
        let of = if stats.at < statistics.len() {
            String::new()
        } else {
            format!(" of frame {frame}")
        };
        (format!("statistic {}{of}", statistics[at]), stats)
    } else {
        (format!("{name} {}", values.at), values)
    };
    (
        format!(
            "{which}: {} against {} ({:.3e} relative)",
            c.actual, c.expected, c.worst
        ),
        c.worst,
        stats.misses + values.misses,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The grid holds both corners, in order.
    #[test]
    fn test_grid() {
        let g = grid(341);
        assert_eq!((g[0], g[GRID - 1]), (0, 340));
        assert!(g.windows(2).all(|w| w[0] < w[1]));
    }

    /// The account names the worse comparison (a statistic of a later frame
    /// with its frame) and sums both's misses.
    #[test]
    fn test_worse() {
        let stats = Comparison {
            worst: 0.5,
            at: 1,
            actual: 3.0,
            expected: 2.0,
            misses: 1,
        };
        let values = Comparison {
            worst: 0.1,
            misses: 2,
            ..Comparison::default()
        };
        let (account, worst, misses) = worse(stats, &["a", "b"], values, "block");
        assert!(account.starts_with("statistic b: 3 against 2"), "{account}");
        assert_eq!((worst, misses), (0.5, 3));
        let (account, ..) = worse(values, &["a"], stats, "block");
        assert!(account.starts_with("block 1"), "{account}");
        let frames = Comparison { at: 5, ..stats };
        let (account, ..) = worse(frames, &["a", "b"], values, "block");
        assert!(account.starts_with("statistic b of frame 2"), "{account}");
    }
}
