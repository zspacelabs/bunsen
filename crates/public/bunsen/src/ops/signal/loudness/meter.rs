//! [`Bs1770LoudnessMeter`] and its gating blocks.

use alloc::{
    format,
    vec::Vec,
};
use core::f64::consts::PI;

// `std` has these float methods inherently; `core` has them through `Float`.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;
use serde::{
    Deserialize,
    Serialize,
};

use super::numpy::{
    numpy_sum,
    round_half_even,
};
use crate::{
    errors::{
        BunsenResult,
        ConstraintError,
        WithOkOrPanic,
    },
    ops::signal::iir::BiquadCoefficients,
};

/// An ITU-R BS.1770 integrated loudness meter, as pyloudnorm 0.2.0's
/// `Meter(rate, block_size, overlap)` measures with its default
/// `"K-weighting"` filters.
///
/// [`try_integrated_loudness`](Self::try_integrated_loudness) of one to five
/// channels, each `n` samples at `rate` Hz:
///
/// 1. Each channel is K-weighted: pyloudnorm's high shelf, then its high-pass
///    ([`try_k_weighting`](Self::try_k_weighting)), each through `lfilter` from
///    rest.
/// 2. Blocks of `block_seconds`, stepped by `block_seconds·(1 - overlap)`:
///    `round((n/rate - block_seconds) / step) + 1` of them (rounded half to
///    even), block `j` the samples `[⌊block_seconds·(j·(1 - overlap))·rate⌋,
///    ⌊block_seconds·(j·(1 - overlap) + 1)·rate⌋)`, clipped to the signal. Its
///    mean square per channel `z_ij` is the sum of squares over
///    `block_seconds·rate` (a block clipped short still divides by the full
///    length), and its loudness `l_j = -0.691 + 10·log10(Σ_i G_i·z_ij)`, the
///    channel weights `G` [`CHANNEL_WEIGHTS`](Self::CHANNEL_WEIGHTS).
/// 3. The absolute gate keeps blocks with `l_j >=` [`ABSOLUTE_GATE_LUFS`]; the
///    relative threshold is the loudness of their mean squares plus
///    [`RELATIVE_GATE_LU`]; the blocks above both (strictly) give the
///    integrated loudness, `-0.691 + 10·log10(Σ_i G_i·mean_j z_ij)` in LUFS. No
///    block left gives `-inf`.
///
/// Sums are numpy's (pairwise, in its chunks), so a measure is bit-equal to
/// pyloudnorm's where the platform's `sin`, `cos`, `pow` and `log10` are
/// numpy's (`x86_64` Linux); elsewhere it may move in the last bits.
///
/// Samples are `f64`: pyloudnorm filters in its input's dtype, so on a
/// `float32` array it rounds each filter's output to `f32`, which this meter
/// does not.
///
/// [`ABSOLUTE_GATE_LUFS`]: Self::ABSOLUTE_GATE_LUFS
/// [`RELATIVE_GATE_LU`]: Self::RELATIVE_GATE_LU
///
/// # References
///
/// - ITU-R BS.1770-4, *Algorithms to measure audio programme loudness and
///   true-peak audio level*.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Bs1770LoudnessMeter {
    /// The gating block's length, in seconds, `> 0`.
    pub block_seconds: f64,

    /// The blocks' overlap, as a fraction of a block, in `[0, 1)`.
    pub overlap: f64,
}

impl Default for Bs1770LoudnessMeter {
    fn default() -> Self {
        Self::BS1770
    }
}

impl Bs1770LoudnessMeter {
    /// The absolute gate, in LUFS: blocks quieter are never counted.
    pub const ABSOLUTE_GATE_LUFS: f64 = -70.0;
    /// BS.1770's integrated measure: 0.4 s blocks overlapped by 75 %
    /// (pyloudnorm's defaults).
    pub const BS1770: Self = Self {
        block_seconds: 0.4,
        overlap: 0.75,
    };
    /// The channel weights, in pyloudnorm's channel order: left, right,
    /// center, left surround, right surround.
    pub const CHANNEL_WEIGHTS: [f64; 5] = [1.0, 1.0, 1.0, 1.41, 1.41];
    /// The relative gate, in LU below the absolutely gated loudness.
    pub const RELATIVE_GATE_LU: f64 = -10.0;

    /// The K-weighting at `sample_rate`: pyloudnorm's high shelf (+4 dB at
    /// 1500 Hz, `Q = 1/√2`), then its high-pass (38 Hz, `Q = 0.5`), the Audio
    /// EQ Cookbook's biquads, normalized to `a0 = 1` as pyloudnorm writes
    /// them. With `A = 10^(G/40)`, `w = 2π·(f/rate)`, `alpha = sin(w) / (2Q)`:
    ///
    /// ```text
    /// shelf:     b = A·[(A+1) + (A-1)·cos w + 2√A·alpha, -2·((A-1) + (A+1)·cos w),
    ///                   (A+1) + (A-1)·cos w - 2√A·alpha]
    ///            a =   [(A+1) - (A-1)·cos w + 2√A·alpha, 2·((A-1) - (A+1)·cos w),
    ///                   (A+1) - (A-1)·cos w - 2√A·alpha]
    /// high-pass: b = [(1 + cos w)/2, -(1 + cos w), (1 + cos w)/2]
    ///            a = [1 + alpha, -2·cos w, 1 - alpha]
    /// ```
    ///
    /// These are pyloudnorm's approximations of BS.1770's tabulated 48 kHz
    /// filters, designed at any rate.
    ///
    /// # Errors
    ///
    /// A [`ConstraintError`] when `sample_rate` is not finite and positive.
    pub fn try_k_weighting(sample_rate: f64) -> BunsenResult<[BiquadCoefficients; 2]> {
        check_sample_rate("Bs1770LoudnessMeter", sample_rate)?;
        let shelf = {
            let (gain_db, q, corner_hz) = (4.0f64, 1.0 / 2.0f64.sqrt(), 1500.0);
            let a = 10.0f64.powf(gain_db / 40.0);
            let w0 = 2.0 * PI * (corner_hz / sample_rate);
            let alpha = w0.sin() / (2.0 * q);
            let (cos, sqrt_a) = (w0.cos(), a.sqrt());
            let b0 = a * ((a + 1.0) + (a - 1.0) * cos + 2.0 * sqrt_a * alpha);
            let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos);
            let b2 = a * ((a + 1.0) + (a - 1.0) * cos - 2.0 * sqrt_a * alpha);
            let a0 = (a + 1.0) - (a - 1.0) * cos + 2.0 * sqrt_a * alpha;
            let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos);
            let a2 = (a + 1.0) - (a - 1.0) * cos - 2.0 * sqrt_a * alpha;
            normalized([b0, b1, b2], [a0, a1, a2])?
        };
        let high_pass = {
            let (q, cutoff_hz) = (0.5f64, 38.0);
            let w0 = 2.0 * PI * (cutoff_hz / sample_rate);
            let alpha = w0.sin() / (2.0 * q);
            let cos = w0.cos();
            normalized(
                [(1.0 + cos) / 2.0, -(1.0 + cos), (1.0 + cos) / 2.0],
                [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
            )?
        };
        Ok([shelf, high_pass])
    }

    /// [`try_k_weighting`](Self::try_k_weighting), panicking on its error.
    ///
    /// # Panics
    ///
    /// Where [`try_k_weighting`](Self::try_k_weighting) errors.
    pub fn k_weighting(sample_rate: f64) -> [BiquadCoefficients; 2] {
        Self::try_k_weighting(sample_rate).ok_or_panic()
    }

    /// The loudness of each gating block, in LUFS (`-inf` for a silent
    /// block): pyloudnorm's `blockwise_loudness`. `channels` holds one slice
    /// per channel, all of one length.
    ///
    /// # Errors
    ///
    /// As [`try_integrated_loudness`](Self::try_integrated_loudness).
    pub fn try_block_loudness(
        &self,
        sample_rate: f64,
        channels: &[&[f64]],
    ) -> BunsenResult<Vec<f64>> {
        Ok(self.try_gating_blocks(sample_rate, channels)?.loudness)
    }

    /// The gated integrated loudness of `channels` (one slice per channel,
    /// all of one length, in [`CHANNEL_WEIGHTS`](Self::CHANNEL_WEIGHTS)'
    /// order) at `sample_rate`, in LUFS; `-inf` when no block passes the
    /// gates (silence among them).
    ///
    /// # Errors
    ///
    /// A [`ConstraintError`] when the meter's block or overlap is out of
    /// range, the sample rate is not finite and positive, there are no
    /// channels or more than five, the channels differ in length, or they
    /// are shorter than one block (`block_seconds·rate` samples; pyloudnorm's
    /// rule).
    pub fn try_integrated_loudness(
        &self,
        sample_rate: f64,
        channels: &[&[f64]],
    ) -> BunsenResult<f64> {
        let blocks = self.try_gating_blocks(sample_rate, channels)?;
        let absolute: Vec<usize> = blocks
            .loudness
            .iter()
            .enumerate()
            .filter(|&(_, &l)| l >= Self::ABSOLUTE_GATE_LUFS)
            .map(|(j, _)| j)
            .collect();
        let relative = blocks.gated_loudness(&absolute) + Self::RELATIVE_GATE_LU;
        let gated: Vec<usize> = blocks
            .loudness
            .iter()
            .enumerate()
            .filter(|&(_, &l)| l > relative && l > Self::ABSOLUTE_GATE_LUFS)
            .map(|(j, _)| j)
            .collect();
        Ok(blocks.gated_loudness(&gated))
    }

    /// [`try_integrated_loudness`](Self::try_integrated_loudness), panicking
    /// on its error.
    ///
    /// # Panics
    ///
    /// Where [`try_integrated_loudness`](Self::try_integrated_loudness)
    /// errors.
    pub fn integrated_loudness(
        &self,
        sample_rate: f64,
        channels: &[&[f64]],
    ) -> f64 {
        self.try_integrated_loudness(sample_rate, channels)
            .ok_or_panic()
    }

    /// The K-weighted mean squares and loudness of each gating block.
    fn try_gating_blocks(
        &self,
        sample_rate: f64,
        channels: &[&[f64]],
    ) -> BunsenResult<GatingBlocks> {
        const OWNER: &str = "Bs1770LoudnessMeter";
        if !(self.block_seconds.is_finite() && self.block_seconds > 0.0) {
            return Err(ConstraintError::out_of_range(
                OWNER,
                "block_seconds",
                self.block_seconds,
                "> 0, finite",
            )
            .into());
        }
        if !(0.0..1.0).contains(&self.overlap) {
            return Err(
                ConstraintError::out_of_range(OWNER, "overlap", self.overlap, "[0, 1)").into(),
            );
        }
        check_sample_rate(OWNER, sample_rate)?;
        if channels.is_empty() || channels.len() > Self::CHANNEL_WEIGHTS.len() {
            return Err(ConstraintError::out_of_range(
                OWNER,
                "channels",
                channels.len(),
                format!("[1, {}]", Self::CHANNEL_WEIGHTS.len()),
            )
            .into());
        }
        let samples = channels[0].len();
        if let Some(c) = channels.iter().position(|ch| ch.len() != samples) {
            return Err(ConstraintError::out_of_range(
                OWNER,
                format!("channels[{c}].len()"),
                channels[c].len(),
                format!("{samples} (channel 0's length)"),
            )
            .into());
        }
        let block_samples = self.block_seconds * sample_rate;
        if (samples as f64) < block_samples {
            return Err(ConstraintError::out_of_range(
                OWNER,
                "samples",
                samples,
                format!(">= {block_samples} (one {} s block)", self.block_seconds),
            )
            .into());
        }

        let filters = Self::try_k_weighting(sample_rate)?;
        let squares: Vec<Vec<f64>> = channels
            .iter()
            .map(|ch| {
                let weighted = filters[1].lfilter(&filters[0].lfilter(ch));
                weighted.into_iter().map(|v| v * v).collect()
            })
            .collect();

        let step = 1.0 - self.overlap;
        let duration = samples as f64 / sample_rate;
        let count = round_half_even((duration - self.block_seconds) / (self.block_seconds * step))
            as i64
            + 1;
        let count = count.max(0) as usize;
        let scale = 1.0 / block_samples;
        let mean_squares: Vec<Vec<f64>> = squares
            .iter()
            .map(|sq| {
                (0..count)
                    .map(|j| {
                        let lower = (self.block_seconds * (j as f64 * step) * sample_rate) as usize;
                        let upper =
                            (self.block_seconds * (j as f64 * step + 1.0) * sample_rate) as usize;
                        let (lower, upper) = (lower.min(samples), upper.min(samples));
                        scale * numpy_sum(&sq[lower..upper.max(lower)])
                    })
                    .collect()
            })
            .collect();
        let weights = &Self::CHANNEL_WEIGHTS[..channels.len()];
        let loudness = (0..count)
            .map(|j| {
                let power = weights
                    .iter()
                    .zip(&mean_squares)
                    .fold(0.0, |total, (g, z)| total + g * z[j]);
                -0.691 + 10.0 * power.log10()
            })
            .collect();
        Ok(GatingBlocks {
            mean_squares,
            weights,
            loudness,
        })
    }
}

/// A signal's gating blocks: per-channel mean squares and per-block loudness.
struct GatingBlocks {
    /// `[channel][block]`.
    mean_squares: Vec<Vec<f64>>,

    /// The channels' weights.
    weights: &'static [f64],

    /// Each block's loudness, in LUFS.
    loudness: Vec<f64>,
}

impl GatingBlocks {
    /// The loudness of the mean of the `blocks`' mean squares, per channel,
    /// weighted: `-inf` when `blocks` is empty (pyloudnorm's empty mean,
    /// `nan`, taken as 0).
    fn gated_loudness(
        &self,
        blocks: &[usize],
    ) -> f64 {
        let power = self
            .weights
            .iter()
            .zip(&self.mean_squares)
            .fold(0.0, |total, (g, z)| {
                let mean = if blocks.is_empty() {
                    0.0
                } else {
                    let kept: Vec<f64> = blocks.iter().map(|&j| z[j]).collect();
                    numpy_sum(&kept) / kept.len() as f64
                };
                total + g * mean
            });
        -0.691 + 10.0 * power.log10()
    }
}

/// The cookbook biquad `b / a`, normalized to `a0 = 1` (pyloudnorm's
/// `[b0, b1, b2] / a0`, `[a0, a1, a2] / a0`).
fn normalized(
    b: [f64; 3],
    a: [f64; 3],
) -> BunsenResult<BiquadCoefficients> {
    let a0 = a[0];
    BiquadCoefficients::try_new(b.map(|v| v / a0), a.map(|v| v / a0))
}

/// A sample rate must be finite and positive.
pub(super) fn check_sample_rate(
    owner: &'static str,
    sample_rate: f64,
) -> BunsenResult<()> {
    if sample_rate.is_finite() && sample_rate > 0.0 {
        Ok(())
    } else {
        Err(ConstraintError::out_of_range(owner, "sample_rate", sample_rate, "> 0, finite").into())
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::errors::BunsenErrorCategory;

    /// A full-scale 997 Hz sine on one channel reads about -3.01 LUFS
    /// (BS.1770's calibration; pyloudnorm's cookbook K-weighting is within a
    /// few hundredths of a dB of the tabulated filters there).
    #[test]
    fn test_full_scale_sine_calibration() {
        let rate = 48000.0;
        let x: Vec<f64> = (0..48000 * 2)
            .map(|n| (2.0 * PI * 997.0 * n as f64 / rate).sin())
            .collect();
        let lufs = Bs1770LoudnessMeter::BS1770.integrated_loudness(rate, &[&x]);
        assert!((lufs + 3.01).abs() < 0.05, "{lufs}");
    }

    /// Silence, and a signal whose every block is under the absolute gate,
    /// measure `-inf`, as pyloudnorm's do.
    #[test]
    fn test_silence_is_negative_infinity() {
        let meter = Bs1770LoudnessMeter::default();
        let silent = vec![0.0f64; 16000];
        assert_eq!(
            meter.integrated_loudness(16000.0, &[&silent]),
            f64::NEG_INFINITY
        );
        let blocks = meter.try_block_loudness(16000.0, &[&silent]).unwrap();
        assert_eq!(blocks.len(), 7);
        assert!(blocks.iter().all(|&l| l == f64::NEG_INFINITY));
        let faint: Vec<f64> = (0..16000).map(|n| 1e-6 * ((n % 7) as f64 - 3.0)).collect();
        assert_eq!(
            meter.integrated_loudness(16000.0, &[&faint]),
            f64::NEG_INFINITY
        );
    }

    /// Two identical channels are 3 dB louder than one; a surround channel
    /// weighs 1.41.
    #[test]
    fn test_channel_weights() {
        let meter = Bs1770LoudnessMeter::default();
        let x: Vec<f64> = (0..24000)
            .map(|n| 0.1 * (2.0 * PI * 440.0 * n as f64 / 24000.0).sin())
            .collect();
        let silent = vec![0.0f64; x.len()];
        let one = meter.integrated_loudness(24000.0, &[&x]);
        let two = meter.integrated_loudness(24000.0, &[&x, &x]);
        assert!((two - one - 10.0 * 2.0f64.log10()).abs() < 1e-12);
        let surround = meter.integrated_loudness(24000.0, &[&silent, &silent, &silent, &x]);
        assert!((surround - one - 10.0 * 1.41f64.log10()).abs() < 1e-12);
    }

    /// The meter refuses what pyloudnorm refuses (fewer samples than a block,
    /// more than five channels) and out-of-range settings.
    #[test]
    fn test_refusals() {
        let meter = Bs1770LoudnessMeter::default();
        let x = vec![0.1f64; 6399];
        let y = vec![0.1f64; 6400];
        for (meter, rate, channels, field) in [
            (meter, 16000.0, vec![&x[..]], "samples"),
            (meter, 16000.0, vec![], "channels"),
            (meter, 16000.0, vec![&y[..]; 6], "channels"),
            (meter, 16000.0, vec![&y[..], &x[..]], "channels[1].len()"),
            (meter, 0.0, vec![&y[..]], "sample_rate"),
            (
                Bs1770LoudnessMeter {
                    overlap: 1.0,
                    ..meter
                },
                16000.0,
                vec![&y[..]],
                "overlap",
            ),
            (
                Bs1770LoudnessMeter {
                    block_seconds: 0.0,
                    ..meter
                },
                16000.0,
                vec![&y[..]],
                "block_seconds",
            ),
        ] {
            let e = meter.try_integrated_loudness(rate, &channels).unwrap_err();
            assert_eq!(e.category(), BunsenErrorCategory::Constraint);
            assert!(
                e.to_string()
                    .contains(&format!("Bs1770LoudnessMeter.{field}:")),
                "{e}"
            );
        }
        assert!(meter.try_integrated_loudness(16000.0, &[&y]).is_ok());
    }
}
