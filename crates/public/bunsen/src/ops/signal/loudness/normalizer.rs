//! [`LimitedLoudnessNormalizer`] and its trace.

use alloc::{
    vec,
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
    Bs1770LoudnessMeter,
    SmoothPeakLimiter,
    limiter::window_peaks,
    meter::check_sample_rate,
    numpy::round_half_even,
};
use crate::errors::{
    BunsenResult,
    ConstraintError,
    WithOkOrPanic,
};

/// Loudness normalization to a target, by one gain, under a
/// [`SmoothPeakLimiter`]: the dynamics are kept, transients are pulled under
/// the ceiling.
///
/// [`try_normalize`](Self::try_normalize) of mono samples `y` at `rate` Hz:
///
/// 1. The loudness before, `L0`, by the [`meter`](Self::meter), `y` padded with
///    zeros to `round(rate · measure_seconds)` samples (rounded half to even)
///    when shorter.
/// 2. The gain: `min(max_gain_db, target_lufs - L0)` when `L0` is finite and
///    above `quiet_floor_lufs`, else 0 (no gain).
/// 3. Up to `max_passes` passes: the [`limiter`](Self::limiter) at the gain
///    (its window peaks taken once, from `y`), then the loudness after, `L`,
///    measured as in 1. The passes stop when `L` is not finite, there was no
///    gain to give (2.), the gain has reached `max_gain_db`, or the shortfall
///    `target_lufs - L` is under `settle_lu` (at or past the target, or near
///    enough); otherwise the gain takes the shortfall on, capped at
///    `max_gain_db`, making up what the limiter took, and the next pass runs.
/// 4. The last pass's output, scaled down to the limiter's ceiling when its
///    peak is above it.
///
/// Every step is in `f64`, as the release computes it with numpy, scipy and
/// pyloudnorm; see the [module docs](super) for what each matches.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LimitedLoudnessNormalizer {
    /// The loudness target, in LUFS.
    pub target_lufs: f64,

    /// The most gain given, in dB.
    pub max_gain_db: f64,

    /// At or below this loudness (in LUFS) the input is left ungained.
    pub quiet_floor_lufs: f64,

    /// The most passes of gain under the limiter, `>= 1`.
    pub max_passes: usize,

    /// A pass this close under the target (in LU) settles the gain, `>= 0`.
    pub settle_lu: f64,

    /// Inputs shorter than this (in seconds) are measured padded with zeros
    /// to it, `>= 0`.
    pub measure_seconds: f64,

    /// The loudness meter.
    pub meter: Bs1770LoudnessMeter,

    /// The peak limiter, whose ceiling also bounds the output.
    pub limiter: SmoothPeakLimiter,
}

impl Default for LimitedLoudnessNormalizer {
    fn default() -> Self {
        Self::SPEECH_MINUS_16_LUFS
    }
}

/// One pass of [`LimitedLoudnessNormalizer::try_normalize`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoudnessNormalizationPass {
    /// The gain the pass gave, in dB.
    pub gain_db: f64,

    /// Whether the limiter reduced any window.
    pub limited: bool,

    /// The loudness after the pass, in LUFS.
    pub after_lufs: f64,
}

/// The output of [`LimitedLoudnessNormalizer::try_normalize`], with its trace.
#[derive(Clone, Debug, PartialEq)]
pub struct LoudnessNormalization {
    /// The normalized samples.
    pub samples: Vec<f64>,

    /// The input's loudness, in LUFS (`-inf` for silence).
    pub before_lufs: f64,

    /// The passes run, at least one.
    pub passes: Vec<LoudnessNormalizationPass>,

    /// Whether the last pass's peak was above the ceiling and the output was
    /// scaled down to it.
    pub ceiling_scaled: bool,
}

impl LimitedLoudnessNormalizer {
    /// Speech to -16 LUFS: at most +24 dB, none at or below -55 LUFS, up to
    /// three passes settling within 0.06 LU, short inputs measured over at
    /// least 0.4 s, under [`SmoothPeakLimiter::SPEECH`] (a -1.35 dB ceiling)
    /// and the [`BS1770`](Bs1770LoudnessMeter::BS1770) meter.
    pub const SPEECH_MINUS_16_LUFS: Self = Self {
        target_lufs: -16.0,
        max_gain_db: 24.0,
        quiet_floor_lufs: -55.0,
        max_passes: 3,
        settle_lu: 0.06,
        measure_seconds: 0.4,
        meter: Bs1770LoudnessMeter::BS1770,
        limiter: SmoothPeakLimiter::SPEECH,
    };

    /// `samples` (mono, at `sample_rate`) normalized; see the type's docs.
    /// Empty samples give empty samples.
    ///
    /// # Errors
    ///
    /// A [`ConstraintError`] when a setting is out of its range or the sample
    /// rate is not finite and positive; the meter's and the limiter's errors
    /// ([`Bs1770LoudnessMeter::try_integrated_loudness`],
    /// [`SmoothPeakLimiter::try_peak_window`]), among them a padded length
    /// still short of the meter's block.
    pub fn try_normalize(
        &self,
        samples: &[f64],
        sample_rate: f64,
    ) -> BunsenResult<LoudnessNormalization> {
        const OWNER: &str = "LimitedLoudnessNormalizer";
        for (field, value) in [
            ("target_lufs", self.target_lufs),
            ("max_gain_db", self.max_gain_db),
            ("quiet_floor_lufs", self.quiet_floor_lufs),
        ] {
            if !value.is_finite() {
                return Err(ConstraintError::out_of_range(OWNER, field, value, "finite").into());
            }
        }
        for (field, value) in [
            ("settle_lu", self.settle_lu),
            ("measure_seconds", self.measure_seconds),
        ] {
            if !(value.is_finite() && value >= 0.0) {
                return Err(
                    ConstraintError::out_of_range(OWNER, field, value, ">= 0, finite").into(),
                );
            }
        }
        if self.max_passes == 0 {
            return Err(ConstraintError::zero_or_empty(OWNER, "max_passes").into());
        }
        check_sample_rate(OWNER, sample_rate)?;
        let window = self.limiter.try_peak_window(sample_rate)?;

        let measured = round_half_even(sample_rate * self.measure_seconds) as usize;
        let loudness = |x: &[f64]| -> BunsenResult<f64> {
            if x.len() < measured {
                let mut padded = vec![0.0; measured];
                padded[..x.len()].copy_from_slice(x);
                self.meter.try_integrated_loudness(sample_rate, &[&padded])
            } else {
                self.meter.try_integrated_loudness(sample_rate, &[x])
            }
        };

        let before_lufs = loudness(samples)?;
        let usable = before_lufs.is_finite() && before_lufs > self.quiet_floor_lufs;
        let mut gain_db = if usable {
            self.max_gain_db.min(self.target_lufs - before_lufs)
        } else {
            0.0
        };
        let peaks = window_peaks(samples, window);
        let mut passes = Vec::with_capacity(self.max_passes);
        let mut out = Vec::new();
        for _ in 0..self.max_passes {
            let limited = self
                .limiter
                .apply_to_peaks(samples, &peaks, window, gain_db);
            out = limited.samples;
            let after_lufs = loudness(&out)?;
            passes.push(LoudnessNormalizationPass {
                gain_db,
                limited: limited.limited,
                after_lufs,
            });
            if !after_lufs.is_finite()
                || !usable
                || gain_db >= self.max_gain_db
                || self.target_lufs - after_lufs < self.settle_lu
            {
                break;
            }
            gain_db = self
                .max_gain_db
                .min(gain_db + self.target_lufs - after_lufs);
        }

        let ceiling = self.limiter.ceiling();
        let peak = out.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let ceiling_scaled = peak > ceiling;
        if ceiling_scaled {
            let scale = ceiling / peak;
            out.iter_mut().for_each(|v| *v *= scale);
        }
        Ok(LoudnessNormalization {
            samples: out,
            before_lufs,
            passes,
            ceiling_scaled,
        })
    }

    /// [`try_normalize`](Self::try_normalize), panicking on its error.
    ///
    /// # Panics
    ///
    /// Where [`try_normalize`](Self::try_normalize) errors.
    pub fn normalize(
        &self,
        samples: &[f64],
        sample_rate: f64,
    ) -> LoudnessNormalization {
        self.try_normalize(samples, sample_rate).ok_or_panic()
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use super::*;
    use crate::errors::BunsenErrorCategory;

    /// A steady tone reaches the target in one unlimited pass.
    #[test]
    fn test_tone_reaches_target() {
        let normalizer = LimitedLoudnessNormalizer::SPEECH_MINUS_16_LUFS;
        let tone: Vec<f64> = (0..16000)
            .map(|n| 0.02 * (2.0 * PI * 440.0 * n as f64 / 16000.0).sin())
            .collect();
        let out = normalizer.normalize(&tone, 16000.0);
        assert_eq!(out.passes.len(), 1);
        assert!(!out.passes[0].limited);
        assert!((out.passes[0].after_lufs + 16.0).abs() < 1e-9, "{out:?}");
        assert!(!out.ceiling_scaled);
    }

    /// Silence and empty input pass through ungained, measured `-inf`.
    #[test]
    fn test_silence_passes_through() {
        let normalizer = LimitedLoudnessNormalizer::default();
        let out = normalizer.normalize(&[0.0; 800], 16000.0);
        assert_eq!(out.before_lufs, f64::NEG_INFINITY);
        assert_eq!(out.samples, vec![0.0; 800]);
        assert_eq!(out.passes.len(), 1);
        assert_eq!(out.passes[0].gain_db, 0.0);
        let out = normalizer.normalize(&[], 16000.0);
        assert!(out.samples.is_empty());
        assert_eq!(out.before_lufs, f64::NEG_INFINITY);
    }

    /// Clicks over quiet noise are limited; the passes make up the loudness
    /// the limiter took, and the output stays under the ceiling.
    #[test]
    fn test_clicks_take_more_passes() {
        let normalizer = LimitedLoudnessNormalizer::SPEECH_MINUS_16_LUFS;
        let mut x: Vec<f64> = (0..8000)
            .map(|n| 0.01 * (((n * 7919) % 101) as f64 / 50.0 - 1.0))
            .collect();
        for n in (0..8000).step_by(1600) {
            x[n] = 0.9;
        }
        let out = normalizer.normalize(&x, 16000.0);
        assert!(out.passes.len() > 1, "{:?}", out.passes);
        assert!(out.passes.iter().all(|p| p.limited));
        assert!(out.passes[1].gain_db > out.passes[0].gain_db);
        let ceiling = normalizer.limiter.ceiling();
        assert!(out.samples.iter().all(|v| v.abs() <= ceiling));
    }

    /// Out-of-range settings are refused.
    #[test]
    fn test_refusals() {
        let ok = LimitedLoudnessNormalizer::SPEECH_MINUS_16_LUFS;
        for (normalizer, field) in [
            (
                LimitedLoudnessNormalizer {
                    max_passes: 0,
                    ..ok
                },
                "LimitedLoudnessNormalizer.max_passes:",
            ),
            (
                LimitedLoudnessNormalizer {
                    target_lufs: f64::NAN,
                    ..ok
                },
                "LimitedLoudnessNormalizer.target_lufs:",
            ),
            (
                LimitedLoudnessNormalizer {
                    settle_lu: -1.0,
                    ..ok
                },
                "LimitedLoudnessNormalizer.settle_lu:",
            ),
            (
                LimitedLoudnessNormalizer {
                    measure_seconds: 0.1,
                    ..ok
                },
                "Bs1770LoudnessMeter.samples:",
            ),
        ] {
            let e = normalizer.try_normalize(&[0.1; 100], 16000.0).unwrap_err();
            assert_eq!(e.category(), BunsenErrorCategory::Constraint);
            assert!(e.to_string().contains(field), "{field}: {e}");
        }
    }
}
