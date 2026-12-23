//! [`CaramelBestOfScorer`]: Caramel-2's release scorer of a take's candidates.

use alloc::{
    vec,
    vec::Vec,
};
use core::ops::Range;

use burn::{
    Tensor,
    prelude::TensorData,
    tensor::Device,
};
// `std` has these float methods inherently; `core` has them through `Float`.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

use crate::{
    errors::{
        BunsenResult,
        ConstraintError,
    },
    ops::signal::{
        fft::{
            irfft_rows,
            rfft_rows,
        },
        iir::{
            ButterworthDesign,
            SecondOrderSections,
        },
    },
};

/// The name a best-of-N take's notes go under: a stream's, which speaks the
/// first candidate alone.
pub const CARAMEL_BEST_OF: &str = "caramel-2-best-of";

/// One candidate take, as [`CaramelBestOfScorer`] reads it.
#[derive(Clone, Debug, PartialEq)]
pub struct CaramelBestOfCandidate {
    /// `[frames · F]`, row-major: its latents, a row of `F` per latent frame
    /// (a take's `[N, P, F]` patches read as `[N · P, F]`), `F` the reference
    /// latent's width.
    pub latents: Vec<f32>,

    /// Its rendered samples, mono, at the scorer's rate.
    pub samples: Vec<f32>,

    /// Whether its stop ended it (otherwise a cap did).
    pub stopped: bool,
}

/// What [`CaramelBestOfScorer`] measured of a candidate, each named as
/// caramel.py's `_score_candidates` names it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CaramelBestOfFeatures {
    /// `dur`: its length, in seconds.
    pub duration: f64,

    /// `hnr`: its harmonic clarity, the median over its voiced frames of the
    /// highest normalized autocorrelation at a pitch lag (65 to 400 Hz); 0
    /// with fewer than four voiced frames.
    pub hnr: f64,

    /// `fry_frac`: the share of its voiced frames whose highest lag is a
    /// pitch under 79 Hz (creak, vocal fry); 1 with fewer than four voiced
    /// frames.
    pub fry_fraction: f64,

    /// `bleed`: the murmur in its pauses, the 75th percentile of its quiet
    /// frames' RMS in the 150-3400 Hz band (those at or under the 35th
    /// percentile) over the 90th percentile of every frame's, the first and
    /// last 15 frames left out when it has more than 40.
    pub bleed: f64,

    /// `bleed_pen`: [`bleed`](Self::bleed) past 0.03, or 0.
    pub bleed_penalty: f64,

    /// `sim`: its speaker match, the cosine of the mean of its latent rows
    /// (those whose norm is at least the 25th percentile's, when it has more
    /// than four) with the voice's reference latent.
    pub similarity: f64,

    /// `dur_dev`: its length's distance from the candidates' median, over
    /// the median (at least 1 s).
    pub duration_deviation: f64,

    /// `stop_pen`: 0 for a candidate its stop ended, 3.5 for one a cap cut.
    pub stop_penalty: f64,

    /// `score`: `2.6·hnr - 2.2·fry_frac - 3.5·bleed_pen + 1.6·sim -
    /// 2.2·dur_dev - stop_pen`.
    pub score: f64,
}

/// A choice among candidates ([`CaramelBestOfScorer::pick`]).
#[derive(Clone, Debug, PartialEq)]
pub struct CaramelBestOfPick {
    /// The chosen candidate's index: the first with the highest score; the
    /// first when none is scored.
    pub chosen: usize,

    /// The median length, in seconds, the candidates' lengths are measured
    /// against: the stopped candidates', or every candidate's when none
    /// stopped; `None` for a single candidate.
    pub median_duration: Option<f64>,

    /// Each candidate's features; `None` for one not scored: shorter than
    /// four analysis windows, or the only candidate.
    pub features: Vec<Option<CaramelBestOfFeatures>>,
}

/// Caramel-2's release scorer of a best-of-N take's candidates (caramel.py's
/// `_score_candidates`): each candidate rendered, measured for single-voice
/// clarity, clean pauses, speaker match and pace, and the best kept.
///
/// Per candidate ([`CaramelBestOfFeatures`]), in 30 ms frames every 10 ms:
///
/// 1. clarity: band-passed to 80-3400 Hz (Butterworth, order 3), the frames
///    louder than 0.012 RMS and a quarter of the 90th percentile's are voiced;
///    each voiced frame's autocorrelation, by a 4096-point FFT ([`rfft_rows`],
///    its power, [`irfft_rows`]), normalized by its energy, peaks at a pitch
///    lag. The median peak is the harmonic clarity; the share of peaks at a
///    pitch under 79 Hz, the fry;
/// 2. pauses: band-passed to 150-3400 Hz, the quiet frames' level over the loud
///    frames' is the bleed;
/// 3. speaker: the candidate's latents against the voice's reference latent
///    ([`VoxCpmVoice::latent`](crate::kits::speech::tts::voxcpm::VoxCpmVoice::latent));
/// 4. pace and ending: the distance of its length from the candidates' median,
///    and whether its stop ended it.
///
/// The filters run on the host in `f64`, as scipy's
/// ([`ops::signal::iir`](crate::ops::signal::iir)); the frames are `f32`, as
/// the release's; the transforms run on a device, every scored candidate's
/// voiced frames in one batch. The windows, lags and bands are set by the
/// sample rate as the release sets them for its 48 kHz.
///
/// ## Discussion
///
/// The scorer is the release's heuristic, its weights and thresholds its
/// own; it serves
/// [`VoxCpmEngine`](crate::kits::speech::tts::voxcpm::driver::VoxCpmEngine)'s
/// best-of-N takes, so it lives with the engine, built on the general
/// [`ops::signal`](crate::ops::signal) pieces it calls.
#[derive(Clone, Debug)]
pub struct CaramelBestOfScorer {
    sample_rate: u32,
    voice_band: SecondOrderSections,
    mid_band: SecondOrderSections,
    window: usize,
    hop: usize,
    lag_low: usize,
    lag_high: usize,
    fry_lag: usize,
}

/// What a scored candidate's host analysis leaves for the transforms: its
/// voiced frames' rows in the batch, its bleed and its speaker match.
struct CaramelBestOfPartial {
    voiced: Range<usize>,
    bleed: f64,
    similarity: f64,
}

impl CaramelBestOfScorer {
    /// The bleed under which a candidate is not penalized.
    pub const BLEED_ALLOWANCE: f64 = 0.03;
    /// The frames past which the bleed leaves out
    /// [`BLEED_TRIM`](Self::BLEED_TRIM) at each end.
    pub const BLEED_MIN_FRAMES: usize = 40;
    /// The frames left out at each end for the bleed, when there are more
    /// than [`BLEED_MIN_FRAMES`](Self::BLEED_MIN_FRAMES).
    pub const BLEED_TRIM: usize = 15;
    /// The quietest frame RMS that is voiced, whatever the take's level.
    pub const MIN_VOICED_RMS: f64 = 0.012;
    /// The autocorrelation's transform length.
    pub const N_FFT: usize = 4096;
    /// The penalty of a candidate a cap cut.
    pub const STOP_PENALTY: f64 = 3.5;

    /// The clarity band: 80-3400 Hz, Butterworth of order 3.
    pub fn voice_band() -> ButterworthDesign {
        ButterworthDesign::band_pass(3, 80.0, 3400.0)
    }

    /// The bleed band: 150-3400 Hz, Butterworth of order 3.
    pub fn mid_band() -> ButterworthDesign {
        ButterworthDesign::band_pass(3, 150.0, 3400.0)
    }

    /// The scorer at `sample_rate`: its bands designed, its frames 30 ms
    /// every 10 ms, its pitch lags 65 to 400 Hz and its fry lag 79 Hz, each
    /// a whole number of samples as the release truncates them.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a
    /// rate whose Nyquist frequency is under the bands (under 6800 Hz), or
    /// whose frames or lags do not fit the transform.
    pub fn try_new(sample_rate: u32) -> BunsenResult<Self> {
        const OWNER: &str = "CaramelBestOfScorer";
        let rate = f64::from(sample_rate);
        let voice_band = Self::voice_band().try_sos(rate)?;
        let mid_band = Self::mid_band().try_sos(rate)?;
        let window = (0.030 * rate) as usize;
        let hop = (0.010 * rate) as usize;
        let (lag_low, lag_high, fry_lag) = (
            (rate / 400.0) as usize,
            (rate / 65.0) as usize,
            (rate / 79.0) as usize,
        );
        if hop == 0 || window > Self::N_FFT || 2 * lag_high > Self::N_FFT {
            return Err(ConstraintError::out_of_range(
                OWNER,
                "sample_rate",
                sample_rate,
                format_args!(
                    "a rate whose 30 ms frames and 65 Hz lags fit a {}-point transform",
                    Self::N_FFT
                ),
            )
            .into());
        }
        Ok(Self {
            sample_rate,
            voice_band,
            mid_band,
            window,
            hop,
            lag_low,
            lag_high,
            fry_lag,
        })
    }

    /// The rate it scores at, in Hz.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// The analysis window, in samples (30 ms).
    pub fn window(&self) -> usize {
        self.window
    }

    /// The candidate to keep of `candidates` against `reference`, the voice's
    /// reference latent (`[F]`), the autocorrelations computed on `device`;
    /// with every candidate's features.
    ///
    /// A single candidate is chosen unscored, as the release chooses it.
    ///
    /// # Panics
    /// With no candidates, or a candidate whose latents are not rows of the
    /// reference's width.
    pub fn pick(
        &self,
        candidates: &[CaramelBestOfCandidate],
        reference: &[f32],
        device: &Device,
    ) -> CaramelBestOfPick {
        assert!(
            !candidates.is_empty(),
            "CaramelBestOfScorer::pick: no candidates"
        );
        if candidates.len() == 1 {
            return CaramelBestOfPick {
                chosen: 0,
                median_duration: None,
                features: vec![None],
            };
        }
        let width = reference.len();
        let reference_norm = f32_norm(reference);
        let reference: Vec<f32> = reference
            .iter()
            .map(|&x| x / (reference_norm + 1e-8))
            .collect();

        let rate = f64::from(self.sample_rate);
        let durations: Vec<f64> = candidates
            .iter()
            .map(|c| c.samples.len() as f64 / rate)
            .collect();
        let clean: Vec<f64> = candidates
            .iter()
            .zip(&durations)
            .filter(|(c, _)| c.stopped)
            .map(|(_, &d)| d)
            .collect();
        let median_duration = numpy_median(if clean.is_empty() { &durations } else { &clean });

        let mut frames = Vec::new();
        let partials: Vec<Option<CaramelBestOfPartial>> = candidates
            .iter()
            .map(|c| self.analyze(c, &reference, width, &mut frames))
            .collect();
        let rows = frames.len() / self.window;
        let lags = self.lag_high;
        let autocorrelation = if rows == 0 {
            Vec::new()
        } else {
            let frames =
                Tensor::<2>::from_data(TensorData::new(frames, [rows, self.window]), device);
            let (real, imag) = rfft_rows(frames, Self::N_FFT);
            let power = real.clone() * real + imag.clone() * imag;
            let zeros = power.zeros_like();
            irfft_rows(power, zeros, Self::N_FFT)
                .narrow(1, 0, lags)
                .into_data()
                .iter::<f32>()
                .collect()
        };

        let features: Vec<Option<CaramelBestOfFeatures>> = partials
            .into_iter()
            .zip(candidates)
            .zip(&durations)
            .map(|((partial, candidate), &duration)| {
                let partial = partial?;
                let (hnr, fry_fraction) = if partial.voiced.len() >= 4 {
                    let (peaks, fried): (Vec<f64>, usize) =
                        partial
                            .voiced
                            .clone()
                            .fold((Vec::new(), 0), |(mut peaks, fried), row| {
                                let ac = &autocorrelation[row * lags..(row + 1) * lags];
                                let (peak, lag) = self.peak(ac);
                                peaks.push(f64::from(peak));
                                (peaks, fried + usize::from(lag > self.fry_lag))
                            });
                    (
                        numpy_median(&peaks),
                        fried as f64 / partial.voiced.len() as f64,
                    )
                } else {
                    (0.0, 1.0)
                };
                let bleed_penalty = (partial.bleed - Self::BLEED_ALLOWANCE).max(0.0);
                let duration_deviation =
                    (duration - median_duration).abs() / median_duration.max(1.0);
                let stop_penalty = if candidate.stopped {
                    0.0
                } else {
                    Self::STOP_PENALTY
                };
                let score = 2.6 * hnr - 2.2 * fry_fraction - 3.5 * bleed_penalty
                    + 1.6 * partial.similarity
                    - 2.2 * duration_deviation
                    - stop_penalty;
                Some(CaramelBestOfFeatures {
                    duration,
                    hnr,
                    fry_fraction,
                    bleed: partial.bleed,
                    bleed_penalty,
                    similarity: partial.similarity,
                    duration_deviation,
                    stop_penalty,
                    score,
                })
            })
            .collect();

        let mut chosen = 0;
        let mut best = -1e9;
        for (i, f) in features.iter().enumerate() {
            if let Some(f) = f
                && f.score > best
            {
                (chosen, best) = (i, f.score);
            }
        }
        CaramelBestOfPick {
            chosen,
            median_duration: Some(median_duration),
            features,
        }
    }

    /// A candidate's host analysis: its voiced frames, less their means,
    /// appended to `frames`; its bleed and speaker match. `None` for one
    /// shorter than four windows.
    fn analyze(
        &self,
        candidate: &CaramelBestOfCandidate,
        reference: &[f32],
        width: usize,
        frames: &mut Vec<f32>,
    ) -> Option<CaramelBestOfPartial> {
        let w = self.window;
        if candidate.samples.len() < 4 * w {
            return None;
        }
        let band = f32_samples(self.voice_band.sosfilt(&candidate.samples));
        let rms = self.frame_rms(&band);
        let p90 = numpy_percentile(&widen(&rms), 90.0) + 1e-8;
        let threshold = Self::MIN_VOICED_RMS.max(0.25 * p90) as f32;
        let voiced: Vec<usize> = (0..rms.len()).filter(|&f| rms[f] > threshold).collect();
        let first = frames.len() / w;
        if voiced.len() >= 4 {
            for f in voiced {
                let frame = &band[f * self.hop..f * self.hop + w];
                let mean = (frame.iter().map(|&x| f64::from(x)).sum::<f64>() / w as f64) as f32;
                frames.extend(frame.iter().map(|&x| x - mean));
            }
        }
        let voiced = first..frames.len() / w;

        let mid = f32_samples(self.mid_band.sosfilt(&candidate.samples));
        let mid_rms = widen(&self.frame_rms(&mid));
        let inner = if mid_rms.len() > Self::BLEED_MIN_FRAMES {
            &mid_rms[Self::BLEED_TRIM..mid_rms.len() - Self::BLEED_TRIM]
        } else {
            &mid_rms[..]
        };
        let loud = numpy_percentile(inner, 90.0) + 1e-8;
        let p35 = numpy_percentile(inner, 35.0);
        let quiet: Vec<f64> = inner.iter().copied().filter(|&x| x <= p35).collect();
        let bleed = if quiet.is_empty() {
            0.0
        } else {
            numpy_percentile(&quiet, 75.0) / loud
        };

        Some(CaramelBestOfPartial {
            voiced,
            bleed,
            similarity: latent_similarity(&candidate.latents, reference, width),
        })
    }

    /// Each frame's RMS (`f32`), the frames `window` long every `hop`, as
    /// many as fit.
    fn frame_rms(
        &self,
        x: &[f32],
    ) -> Vec<f32> {
        let w = self.window;
        let count = (x.len() - w) / self.hop + 1;
        (0..count)
            .map(|f| {
                let frame = &x[f * self.hop..f * self.hop + w];
                let energy = frame.iter().map(|&v| f64::from(v * v)).sum::<f64>() / w as f64;
                (energy as f32).sqrt()
            })
            .collect()
    }

    /// The highest of a frame's autocorrelation over the pitch lags,
    /// normalized by its energy (lag 0), and its lag: the first, at a tie.
    fn peak(
        &self,
        ac: &[f32],
    ) -> (f32, usize) {
        let energy = ac[0] + 1e-8;
        let mut best = (f32::NEG_INFINITY, self.lag_low);
        for (lag, &value) in ac.iter().enumerate().take(self.lag_high).skip(self.lag_low) {
            let r = value / energy;
            if r > best.0 {
                best = (r, lag);
            }
        }
        best
    }
}

/// The cosine of a candidate's mean latent with the (unit) reference: the
/// mean over its rows whose norm is at least the 25th percentile's (every
/// row when it has four or fewer).
///
/// # Panics
/// If the latents are not rows of `width`.
fn latent_similarity(
    latents: &[f32],
    reference: &[f32],
    width: usize,
) -> f64 {
    assert!(
        width > 0 && latents.len().is_multiple_of(width),
        "CaramelBestOfScorer: {} latents are not rows of {width}",
        latents.len()
    );
    let rows: Vec<&[f32]> = latents.chunks(width).collect();
    let norms: Vec<f64> = rows.iter().map(|row| f64::from(f32_norm(row))).collect();
    let floor = if rows.len() > 4 {
        numpy_percentile(&norms, 25.0)
    } else {
        f64::NEG_INFINITY
    };
    let active: Vec<&[f32]> = rows
        .iter()
        .zip(&norms)
        .filter(|(_, norm)| **norm >= floor)
        .map(|(&row, _)| row)
        .collect();
    let mean: Vec<f32> = (0..width)
        .map(|j| {
            (active.iter().map(|row| f64::from(row[j])).sum::<f64>() / active.len() as f64) as f32
        })
        .collect();
    let dot: f64 = mean
        .iter()
        .zip(reference)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    dot / (f64::from(f32_norm(&mean)) + 1e-8)
}

/// A vector's Euclidean norm, accumulated in `f64`, as `f32`.
fn f32_norm(x: &[f32]) -> f32 {
    x.iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt() as f32
}

/// `f64` samples rounded to `f32`, as the release casts its filtered bands.
fn f32_samples(x: Vec<f64>) -> Vec<f32> {
    x.into_iter().map(|v| v as f32).collect()
}

/// `f32` values widened to `f64`.
fn widen(x: &[f32]) -> Vec<f64> {
    x.iter().map(|&v| f64::from(v)).collect()
}

/// `numpy.percentile(values, q)`, by its default (linear) method: the sorted
/// values interpolated at `q / 100 · (n - 1)`, from the nearer end as numpy's
/// `_lerp` does.
///
/// # Panics
/// With no values.
fn numpy_percentile(
    values: &[f64],
    q: f64,
) -> f64 {
    assert!(!values.is_empty(), "the percentile of no values");
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let position = q / 100.0 * (n - 1) as f64;
    let below = position.floor();
    let t = position - below;
    let lo = below as usize;
    let (a, b) = (sorted[lo], sorted[(lo + 1).min(n - 1)]);
    let gap = b - a;
    if t >= 0.5 {
        b - gap * (1.0 - t)
    } else {
        a + gap * t
    }
}

/// `numpy.median(values)`: the middle value, or the mean of the middle two.
///
/// # Panics
/// With no values.
fn numpy_median(values: &[f64]) -> f64 {
    assert!(!values.is_empty(), "the median of no values");
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// numpy's percentiles and medians on small cases (numpy 2.2.6's values).
    #[test]
    fn test_numpy_percentile_and_median() {
        let v = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0];
        // np.percentile(v, [25, 35, 75, 90]) = [1.75, 2.45, 5.25, 6.9]
        for (q, want) in [(25.0, 1.75), (35.0, 2.45), (75.0, 5.25), (90.0, 6.9)] {
            let got = numpy_percentile(&v, q);
            assert!((got - want).abs() < 1e-12, "{q}: {got}");
        }
        assert_eq!(numpy_percentile(&[7.0], 90.0), 7.0);
        assert_eq!(numpy_median(&v), 3.5);
        assert_eq!(numpy_median(&[2.0, 9.0, 4.0]), 4.0);
    }

    /// The release's analysis at 48 kHz: 1440-sample windows every 480, lags
    /// 120 to 738 (400 Hz to 65 Hz), the fry lag 607 (79 Hz); its bands are
    /// the release's designs. A rate under the bands is refused.
    #[test]
    fn test_release_settings() {
        let scorer = CaramelBestOfScorer::try_new(48000).unwrap();
        assert_eq!(scorer.sample_rate(), 48000);
        assert_eq!(
            (
                scorer.window,
                scorer.hop,
                scorer.lag_low,
                scorer.lag_high,
                scorer.fry_lag
            ),
            (1440, 480, 120, 738, 607)
        );
        assert_eq!(scorer.voice_band.len(), 3);
        assert!(CaramelBestOfScorer::try_new(24000).is_ok());
        for rate in [150, 6000] {
            assert!(CaramelBestOfScorer::try_new(rate).is_err(), "{rate}");
        }
    }
}
