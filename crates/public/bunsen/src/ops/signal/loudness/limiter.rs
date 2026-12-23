//! [`SmoothPeakLimiter`] and its output.

use alloc::{
    format,
    vec::Vec,
};

// `std` has these float methods inherently; `core` has them through `Float`.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;
use serde::{
    Deserialize,
    Serialize,
};

use super::{
    meter::check_sample_rate,
    numpy::numpy_sum,
};
use crate::errors::{
    BunsenResult,
    ConstraintError,
    WithOkOrPanic,
};

/// The floor under a scaled window peak before its gain reduction is taken
/// (a silent window then needs none).
const PEAK_FLOOR: f64 = 1e-9;

/// A smooth peak limiter: a gain, reduced where the gained signal's peaks
/// would pass a ceiling, by an envelope that is held and smoothed so that it
/// moves slowly around transients.
///
/// [`try_apply`](Self::try_apply) of samples `y` at `rate` Hz under a gain
/// of `gain_db`:
///
/// 1. Peaks: `|y|`'s maximum over each window of `⌊rate · peak_window_seconds⌋`
///    samples (numpy's `maximum.reduceat`; the last window may be short).
/// 2. Trim: each window's reduction to the ceiling, `min(0, 20·log10(ceiling /
///    max(peak·10^(gain_db/20), 1e-9)))` dB, the ceiling `10^(ceiling_db/20)`.
///    When no window needs one, the output is `y·10^(gain_db/20)` and nothing
///    below runs.
/// 3. Hold: a minimum filter over `hold_width` windows, shifted by
///    `hold_origin` (scipy's `minimum_filter1d(trim, hold_width,
///    origin=hold_origin, mode="nearest")`): window `k` takes the least trim of
///    windows `k - hold_width/2 - hold_origin ..= k + (hold_width -
///    hold_width/2 - 1) - hold_origin`, the ends repeated. A positive origin
///    holds a reduction longer after a peak than before it.
/// 4. Smoothing: a Gaussian of `smoothing_sigma` windows, truncated at
///    `smoothing_truncate` σ (radius `⌊truncate·σ + 0.5⌋`), normalized to sum 1
///    (scipy's `gaussian_filter1d(held, sigma, truncate=truncate,
///    mode="nearest")`, in its order of operations).
/// 5. Envelope: the smoothed trims, one per window start, linearly interpolated
///    to sample `i` at `i / window` (numpy's `interp`; past the last window's
///    start, its value). The output is `y·10^((gain_db + envelope)/20)`.
///
/// The hold spreads each reduction over the windows around a peak before
/// the smoothing rounds its edges, so a peak sits on the flat of its trim
/// and the gained signal stays at or under the ceiling there.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SmoothPeakLimiter {
    /// The ceiling, in dB of full scale.
    pub ceiling_db: f64,

    /// The peak window's length, in seconds: `⌊rate · peak_window_seconds⌋`
    /// samples, at least one.
    pub peak_window_seconds: f64,

    /// The hold's (minimum filter's) width, in windows, `>= 1`.
    pub hold_width: usize,

    /// The hold's origin, in windows, from `-(hold_width / 2)` to
    /// `(hold_width - 1) / 2` (scipy's rule): positive holds longer after a
    /// peak.
    pub hold_origin: isize,

    /// The smoothing Gaussian's σ, in windows, `> 0`.
    pub smoothing_sigma: f64,

    /// Where the Gaussian is truncated, in σ, `>= 0`.
    pub smoothing_truncate: f64,
}

/// The output of [`SmoothPeakLimiter::try_apply`].
#[derive(Clone, Debug, PartialEq)]
pub struct PeakLimiterOutput {
    /// The gained, limited samples.
    pub samples: Vec<f64>,

    /// Whether any window needed a reduction (else the samples are only
    /// gained).
    pub limited: bool,
}

impl SmoothPeakLimiter {
    /// A smooth limiter for speech: 1 ms windows, a ceiling of -1.35 dB, a
    /// 45-window hold at origin 10 (32 windows after a peak, 12 before), and
    /// a Gaussian of σ 4 windows truncated at 2.5 σ.
    pub const SPEECH: Self = Self {
        ceiling_db: -1.35,
        peak_window_seconds: 0.001,
        hold_width: 45,
        hold_origin: 10,
        smoothing_sigma: 4.0,
        smoothing_truncate: 2.5,
    };

    /// The ceiling as a linear amplitude, `10^(ceiling_db / 20)`.
    pub fn ceiling(&self) -> f64 {
        10.0f64.powf(self.ceiling_db / 20.0)
    }

    /// The peak window at `sample_rate`, in samples: `⌊sample_rate ·
    /// peak_window_seconds⌋`.
    ///
    /// # Errors
    ///
    /// A [`ConstraintError`] when a setting is out of its range, the sample
    /// rate is not finite and positive, or the window is under one sample.
    pub fn try_peak_window(
        &self,
        sample_rate: f64,
    ) -> BunsenResult<usize> {
        const OWNER: &str = "SmoothPeakLimiter";
        if !self.ceiling_db.is_finite() {
            return Err(ConstraintError::out_of_range(
                OWNER,
                "ceiling_db",
                self.ceiling_db,
                "finite",
            )
            .into());
        }
        if self.hold_width == 0 {
            return Err(ConstraintError::zero_or_empty(OWNER, "hold_width").into());
        }
        let (low, high) = (
            -((self.hold_width / 2) as isize),
            ((self.hold_width - 1) / 2) as isize,
        );
        if !(low..=high).contains(&self.hold_origin) {
            return Err(ConstraintError::out_of_range(
                OWNER,
                "hold_origin",
                self.hold_origin,
                format!("[{low}, {high}]"),
            )
            .into());
        }
        if !(self.smoothing_sigma.is_finite() && self.smoothing_sigma > 0.0) {
            return Err(ConstraintError::out_of_range(
                OWNER,
                "smoothing_sigma",
                self.smoothing_sigma,
                "> 0, finite",
            )
            .into());
        }
        if !(self.smoothing_truncate.is_finite() && self.smoothing_truncate >= 0.0) {
            return Err(ConstraintError::out_of_range(
                OWNER,
                "smoothing_truncate",
                self.smoothing_truncate,
                ">= 0, finite",
            )
            .into());
        }
        check_sample_rate(OWNER, sample_rate)?;
        let window = (sample_rate * self.peak_window_seconds).floor();
        if !(window.is_finite() && window >= 1.0) {
            return Err(ConstraintError::out_of_range(
                OWNER,
                "peak_window_seconds",
                self.peak_window_seconds,
                format!(">= one sample ({}) at {sample_rate} Hz", 1.0 / sample_rate),
            )
            .into());
        }
        Ok(window as usize)
    }

    /// `samples` gained by `gain_db` and limited at `sample_rate`; see the
    /// type's docs.
    ///
    /// # Errors
    ///
    /// As [`try_peak_window`](Self::try_peak_window).
    pub fn try_apply(
        &self,
        samples: &[f64],
        sample_rate: f64,
        gain_db: f64,
    ) -> BunsenResult<PeakLimiterOutput> {
        let window = self.try_peak_window(sample_rate)?;
        let peaks = window_peaks(samples, window);
        Ok(self.apply_to_peaks(samples, &peaks, window, gain_db))
    }

    /// [`try_apply`](Self::try_apply), panicking on its error.
    ///
    /// # Panics
    ///
    /// Where [`try_apply`](Self::try_apply) errors.
    pub fn apply(
        &self,
        samples: &[f64],
        sample_rate: f64,
        gain_db: f64,
    ) -> PeakLimiterOutput {
        self.try_apply(samples, sample_rate, gain_db).ok_or_panic()
    }

    /// The limiter over `samples` whose window peaks (of `window` samples)
    /// are `peaks`; the settings checked.
    pub(super) fn apply_to_peaks(
        &self,
        samples: &[f64],
        peaks: &[f64],
        window: usize,
        gain_db: f64,
    ) -> PeakLimiterOutput {
        let factor = 10.0f64.powf(gain_db / 20.0);
        let ceiling = self.ceiling();
        let trim: Vec<f64> = peaks
            .iter()
            .map(|&peak| {
                let reduction = 20.0 * (ceiling / (peak * factor).max(PEAK_FLOOR)).log10();
                if reduction < 0.0 { reduction } else { 0.0 }
            })
            .collect();
        if !trim.iter().any(|&t| t < 0.0) {
            return PeakLimiterOutput {
                samples: samples.iter().map(|&y| y * factor).collect(),
                limited: false,
            };
        }
        let held = self.hold(&trim);
        let smooth = self.smooth(&held);
        let window = window as f64;
        let samples = samples
            .iter()
            .enumerate()
            .map(|(i, &y)| {
                let envelope = interpolate(&smooth, i as f64 / window);
                y * 10.0f64.powf((gain_db + envelope) / 20.0)
            })
            .collect();
        PeakLimiterOutput {
            samples,
            limited: true,
        }
    }

    /// scipy's `minimum_filter1d(values, hold_width, origin=hold_origin,
    /// mode="nearest")`.
    fn hold(
        &self,
        values: &[f64],
    ) -> Vec<f64> {
        let before = (self.hold_width / 2) as isize + self.hold_origin;
        let after = (self.hold_width - self.hold_width / 2 - 1) as isize - self.hold_origin;
        (0..values.len() as isize)
            .map(|i| {
                (i - before..=i + after)
                    .map(|k| nearest(values, k))
                    .fold(f64::INFINITY, f64::min)
            })
            .collect()
    }

    /// scipy's `gaussian_filter1d(values, smoothing_sigma,
    /// truncate=smoothing_truncate, mode="nearest")`: its normalized kernel,
    /// and `correlate1d`'s symmetric sum (the center tap, then each pair of
    /// mirrored taps, outermost first).
    fn smooth(
        &self,
        values: &[f64],
    ) -> Vec<f64> {
        let radius = (self.smoothing_truncate * self.smoothing_sigma + 0.5) as isize;
        let scale = -0.5 / (self.smoothing_sigma * self.smoothing_sigma);
        let kernel: Vec<f64> = (-radius..=radius)
            .map(|x| (scale * (x * x) as f64).exp())
            .collect();
        let total = numpy_sum(&kernel);
        let kernel: Vec<f64> = kernel.into_iter().map(|w| w / total).collect();
        let center = radius as usize;
        (0..values.len() as isize)
            .map(|i| {
                let mut out = nearest(values, i) * kernel[center];
                for j in (1..=radius).rev() {
                    out += (nearest(values, i - j) + nearest(values, i + j))
                        * kernel[center - j as usize];
                }
                out
            })
            .collect()
    }
}

/// `|samples|`' maximum over each run of `window` samples (the last may be
/// short): numpy's `maximum.reduceat(abs(samples), arange(0, n, window))`.
pub(super) fn window_peaks(
    samples: &[f64],
    window: usize,
) -> Vec<f64> {
    samples
        .chunks(window)
        .map(|chunk| chunk.iter().fold(0.0f64, |m, v| m.max(v.abs())))
        .collect()
}

/// `values[k]`, the index clamped to the ends (scipy's `mode="nearest"`).
fn nearest(
    values: &[f64],
    k: isize,
) -> f64 {
    values[k.clamp(0, values.len() as isize - 1) as usize]
}

/// numpy's `interp(x, arange(len(values)), values)` for `x >= 0`: the value
/// at a whole `x`, the linear interpolation between neighbours (`slope·(x -
/// j) + values[j]`), the last value at or past the last index.
fn interpolate(
    values: &[f64],
    x: f64,
) -> f64 {
    let last = values.len() - 1;
    if x >= last as f64 {
        return values[last];
    }
    let j = x.floor() as usize;
    if x == j as f64 {
        return values[j];
    }
    // The index spacing is 1: numpy's `(fp[j+1] - fp[j]) / (xp[j+1] - xp[j])`.
    let slope = values[j + 1] - values[j];
    slope * (x - j as f64) + values[j]
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::errors::BunsenErrorCategory;

    /// The hold reaches 32 windows after a reduction and 12 before it, the
    /// ends repeated.
    #[test]
    fn test_hold_window() {
        let mut trim = vec![0.0f64; 100];
        trim[50] = -1.0;
        let held = SmoothPeakLimiter::SPEECH.hold(&trim);
        let reduced: Vec<usize> = (0..100).filter(|&i| held[i] < 0.0).collect();
        assert_eq!(reduced.first(), Some(&38));
        assert_eq!(reduced.last(), Some(&82));
        let mut edge = vec![0.0f64; 20];
        edge[0] = -2.0;
        assert!(
            SmoothPeakLimiter::SPEECH
                .hold(&edge)
                .iter()
                .all(|&v| v == -2.0)
        );
    }

    /// The smoothing preserves a constant, sums its kernel to one, and spreads
    /// a step over its radius (10 windows for σ 4 truncated at 2.5).
    #[test]
    fn test_smoothing() {
        let limiter = SmoothPeakLimiter::SPEECH;
        let flat = limiter.smooth(&[-3.0; 30]);
        assert!(flat.iter().all(|&v| (v + 3.0).abs() < 1e-15));
        let step: Vec<f64> = (0..60).map(|i| if i < 30 { 0.0 } else { -1.0 }).collect();
        let smooth = limiter.smooth(&step);
        assert_eq!(smooth[19], 0.0);
        assert!(smooth[20] < 0.0);
        assert!(smooth[39] > -1.0);
        assert!((smooth[40] + 1.0).abs() < 1e-15);
    }

    /// Without a peak past the ceiling the limiter is a plain gain; with one,
    /// the peak lands at or under the ceiling.
    #[test]
    fn test_apply() {
        let limiter = SmoothPeakLimiter::SPEECH;
        let quiet: Vec<f64> = (0..4800).map(|n| 0.01 * ((n % 13) as f64 - 6.0)).collect();
        let out = limiter.apply(&quiet, 48000.0, 6.0);
        assert!(!out.limited);
        let factor = 10.0f64.powf(6.0 / 20.0);
        assert!(
            out.samples
                .iter()
                .zip(&quiet)
                .all(|(o, q)| *o == q * factor)
        );

        let mut clicked = quiet.clone();
        clicked[2400] = 0.9;
        let out = limiter.apply(&clicked, 48000.0, 6.0);
        assert!(out.limited);
        assert!(out.samples[2400].abs() <= limiter.ceiling() * (1.0 + 1e-12));
        assert_eq!(out.samples.len(), clicked.len());
        assert!(limiter.apply(&[], 48000.0, 6.0).samples.is_empty());
    }

    /// Out-of-range settings are refused.
    #[test]
    fn test_refusals() {
        let ok = SmoothPeakLimiter::SPEECH;
        for (limiter, rate, field) in [
            (ok, 0.0, "sample_rate"),
            (ok, 500.0, "peak_window_seconds"),
            (
                SmoothPeakLimiter {
                    hold_width: 0,
                    ..ok
                },
                48000.0,
                "hold_width",
            ),
            (
                SmoothPeakLimiter {
                    hold_origin: 23,
                    ..ok
                },
                48000.0,
                "hold_origin",
            ),
            (
                SmoothPeakLimiter {
                    smoothing_sigma: 0.0,
                    ..ok
                },
                48000.0,
                "smoothing_sigma",
            ),
            (
                SmoothPeakLimiter {
                    ceiling_db: f64::NAN,
                    ..ok
                },
                48000.0,
                "ceiling_db",
            ),
        ] {
            let e = limiter.try_apply(&[0.5; 10], rate, 0.0).unwrap_err();
            assert_eq!(e.category(), BunsenErrorCategory::Constraint);
            assert!(
                e.to_string()
                    .contains(&format!("SmoothPeakLimiter.{field}:")),
                "{e}"
            );
        }
    }
}
