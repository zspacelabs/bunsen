//! # Loudness
//!
//! Integrated loudness (ITU-R BS.1770) and loudness normalization under a
//! smooth peak limiter, on the host, in `f64`, as pyloudnorm 0.2.0 and scipy
//! compute them.
//!
//! - [`Bs1770LoudnessMeter`]: the gating block and its overlap, a value object;
//!   [`try_integrated_loudness`] measures one to five channels in LUFS:
//!   K-weighting ([`try_k_weighting`], pyloudnorm's cookbook shelf and
//!   high-pass), mean squares over 0.4 s blocks overlapped by 75 %, the
//!   absolute gate at -70 LUFS and the relative gate 10 LU below the absolutely
//!   gated loudness. Silence, or anything every block of which falls under the
//!   absolute gate, measures `-inf`.
//! - [`SmoothPeakLimiter`]: a ceiling and the envelope's shape, a value object:
//!   the peaks of 1 ms windows, each window's gain reduction to the ceiling,
//!   held by a minimum filter, smoothed by a Gaussian and interpolated to the
//!   samples ([`try_apply`]).
//! - [`LimitedLoudnessNormalizer`]: a loudness target, a gain cap, a quiet
//!   floor and up to [`max_passes`] passes of gain under the limiter, then a
//!   last scale to the ceiling ([`try_normalize`], with its
//!   [`LoudnessNormalization`] trace).
//!   [`SPEECH_MINUS_16_LUFS`](LimitedLoudnessNormalizer::SPEECH_MINUS_16_LUFS)
//!   is a speech preset: -16 LUFS, a -1.35 dB ceiling.
//!
//! The meter matches pyloudnorm's `Meter(rate).integrated_loudness(x)` for
//! `f64` samples in its order of operations: its K-weighting coefficients,
//! its block bounds (truncated sample positions, the block count rounded half
//! to even), numpy's pairwise sums, and its gates (the absolute gate `>=`,
//! then both gates strict). The limiter's minimum filter, Gaussian and
//! interpolation are scipy's `minimum_filter1d`, `gaussian_filter1d` (`mode
//! = "nearest"`) and numpy's `interp`, in their orders of operations. The
//! tests hold all three to a fixture written by pyloudnorm, scipy and numpy
//! (`testdata/loudness/loudness.safetensors`, from
//! `validation/tools/gen_caramel2_post_fixtures.py`).
//!
//! ## Discussion
//!
//! Caramel-2's release masters each take to -16 LUFS under this limiter
//! (`_master_audio`): 1 ms peaks, a 45-window hold at origin 10, a Gaussian of
//! σ 4 windows truncated at 2.5 σ, up to three passes of gain (capped at
//! +24 dB, none below -55 LUFS, settled within 0.06 LU), a -1.35 dB ceiling,
//! measuring anything shorter than 0.4 s padded with zeros.
//! [`SPEECH_MINUS_16_LUFS`](LimitedLoudnessNormalizer::SPEECH_MINUS_16_LUFS)
//! holds those settings; the fixture's limiter cases are bit-equal to the
//! release's own `_master_audio` (after its high-pass and presence EQ, with no
//! Opus round trip), checked when the fixture was written.
//!
//! # References
//!
//! - ITU-R BS.1770-4, *Algorithms to measure audio programme loudness and
//!   true-peak audio level*.
//! - Christian Steinmetz and Joshua Reiss, *pyloudnorm: A simple yet flexible
//!   loudness meter in Python* (AES 150th Convention, 2021).
//!
//! [`try_integrated_loudness`]: Bs1770LoudnessMeter::try_integrated_loudness
//! [`try_k_weighting`]: Bs1770LoudnessMeter::try_k_weighting
//! [`try_apply`]: SmoothPeakLimiter::try_apply
//! [`max_passes`]: LimitedLoudnessNormalizer::max_passes
//! [`try_normalize`]: LimitedLoudnessNormalizer::try_normalize

mod limiter;
mod meter;
mod normalizer;
mod numpy;

#[cfg(all(test, feature = "store"))]
mod pyloudnorm_test;

pub use limiter::*;
pub use meter::*;
pub use normalizer::*;
