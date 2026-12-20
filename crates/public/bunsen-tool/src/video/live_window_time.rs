//! [`LiveWindowTimeEstimate`]: the adaptive window processing time D.

use std::time::Duration;

use serde::Serialize;

/// A live run's window processing time D: how long the processor takes over
/// a block of sampled frames (a window's new frames through the driver),
/// estimated from the times measured, as an exponential moving average that
/// rises fast and falls slowly, each time clamped around the estimate.
///
/// Seeded by the warm-up's timed window, D0. Each measured time `m` is
/// first clamped to `[D / OUTLIER_RATIO, D · OUTLIER_RATIO]`, then moves
/// the estimate `D ← D + α (m − D)`, `α` [`RISE`](Self::RISE) when `m`
/// is above `D`, [`FALL`](Self::FALL) when below.
///
/// - **Rises fast:** a window that took longer than D is an overrun: the
///   sampler paused, and the display's delay grew. Half the excess goes into D
///   at once, so the next blocks sample sparser.
/// - **Falls slowly:** an estimate a little high only samples a little sparser,
///   while one a little low overruns. D settles near the upper edge of the
///   windows' jitter: the margin a pipeline with no slack needs.
/// - **Outliers:** a window's cost is nearly constant (the same shapes each
///   time), so a far-off time is a stall (a kernel compile, the host busy), not
///   a new rate. Clamped, one stall raises D by at most half (`1 + RISE ·
///   (OUTLIER_RATIO − 1)`), while a lasting change is followed by up to that
///   factor a window, then half the gap closed a window: a tenfold slowdown is
///   within 10% in seven windows.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct LiveWindowTimeEstimate {
    estimate: Duration,
    observed: usize,
}

impl LiveWindowTimeEstimate {
    /// The weight of a time below the estimate.
    pub const FALL: f64 = 0.125;
    /// The least estimate: a seed of 0 still rises.
    pub const MIN: Duration = Duration::from_millis(1);
    /// The most a time counts above or below the estimate, as a ratio.
    pub const OUTLIER_RATIO: f64 = 2.0;
    /// The weight of a time above the estimate.
    pub const RISE: f64 = 0.5;

    /// An estimate seeded by `seed`, the warm-up's timed window D0 (at
    /// least [`MIN`](Self::MIN)).
    pub fn new(seed: Duration) -> Self {
        Self {
            estimate: seed.max(Self::MIN),
            observed: 0,
        }
    }

    /// The estimate D.
    pub fn estimate(&self) -> Duration {
        self.estimate
    }

    /// The times observed since the seed.
    pub fn observed(&self) -> usize {
        self.observed
    }

    /// Takes in a window's measured processing time.
    ///
    /// # Returns
    /// The estimate after it.
    pub fn observe(
        &mut self,
        measured: Duration,
    ) -> Duration {
        let estimate = self.estimate.as_secs_f64();
        let measured = measured.as_secs_f64().clamp(
            estimate / Self::OUTLIER_RATIO,
            estimate * Self::OUTLIER_RATIO,
        );
        let weight = if measured > estimate {
            Self::RISE
        } else {
            Self::FALL
        };
        self.estimate =
            Duration::from_secs_f64(estimate + weight * (measured - estimate)).max(Self::MIN);
        self.observed += 1;
        self.estimate
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    /// Within a microsecond: the estimate's float arithmetic.
    fn assert_near(
        a: Duration,
        b: Duration,
    ) {
        assert!(a.abs_diff(b) < Duration::from_micros(1), "{a:?} vs {b:?}");
    }

    /// The seed is the estimate; steady times keep it.
    #[test]
    fn test_seed_and_steady() {
        let mut d = LiveWindowTimeEstimate::new(ms(1000));
        assert_eq!(d.estimate(), ms(1000));
        for _ in 0..10 {
            assert_near(d.observe(ms(1000)), ms(1000));
        }
        assert_eq!(d.observed(), 10);
        assert_eq!(
            LiveWindowTimeEstimate::new(Duration::ZERO).estimate(),
            ms(1)
        );
    }

    /// An overrun moves the estimate half way up at once; times below it
    /// bring it down an eighth of the way each.
    #[test]
    fn test_rises_fast_falls_slowly() {
        let mut d = LiveWindowTimeEstimate::new(ms(1000));
        assert_near(d.observe(ms(1500)), ms(1250));
        assert_near(d.observe(ms(1000)), ms(1218) + Duration::from_micros(750));
        let mut last = d.estimate();
        for _ in 0..40 {
            let next = d.observe(ms(1000));
            assert!(next < last && next >= ms(1000));
            last = next;
        }
        assert!(last - ms(1000) < ms(2), "{last:?}");
    }

    /// One stall of ten times D counts as two: D rises by half, not to the
    /// stall; a lasting tenfold change is within 10% in seven windows; a
    /// time near 0 counts as half of D.
    #[test]
    fn test_outliers_are_clamped() {
        let mut d = LiveWindowTimeEstimate::new(ms(1000));
        assert_near(d.observe(ms(10_000)), ms(1500));
        let mut d = LiveWindowTimeEstimate::new(ms(1000));
        let rises: Vec<Duration> = (0..7).map(|_| d.observe(ms(10_000))).collect();
        assert_near(rises[1], ms(2250));
        assert!(rises[5] < ms(9_000) && rises[6] > ms(9_000), "{rises:?}");
        let mut d = LiveWindowTimeEstimate::new(ms(1000));
        assert_near(
            d.observe(Duration::ZERO),
            ms(937) + Duration::from_micros(500),
        );
    }
}
