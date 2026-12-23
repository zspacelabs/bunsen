//! # IIR filters
//!
//! Recursive (infinite impulse response) filters on the host, in `f64`, as
//! scipy designs and applies them: Butterworth designs to second-order
//! sections, `sosfilt` over the sections, a single biquad through `lfilter`,
//! and the Audio EQ Cookbook's peaking equalizer.
//!
//! - [`ButterworthDesign`]: an order and an [`IirBand`] (low-, high- or
//!   band-pass, by cut-offs in Hz), a value object; [`try_sos`] designs it at a
//!   sample rate, as scipy's `butter(order, cutoff, btype, fs=rate,
//!   output="sos")` does.
//! - [`SecondOrderSections`]: the cascade, rows `[b0, b1, b2, a0, a1, a2]` with
//!   `a0 = 1` (scipy's `sos` layout); [`sosfilt`] applies it from a zero state
//!   (scipy's `sosfilt(sos, x)`).
//! - [`BiquadCoefficients`]: one unnormalized biquad `b / a`; [`lfilter`]
//!   applies it from a zero state (scipy's `lfilter(b, a, x)`).
//! - [`RbjPeakingEq`]: a center, a gain in dB and a Q, a value object; its
//!   [`coefficients`] at a sample rate are the cookbook's peaking biquad.
//!
//! The filters take `f32` or `f64` samples and return `f64`, as scipy
//! computes in the result type of `f64` coefficients and the samples. They
//! hold no state between calls: each call filters a whole signal from rest.
//!
//! ## scipy's sections, not a textbook's
//!
//! A filter has many factorings into second-order sections; they differ in
//! which poles and zeros share a section, in the sections' order, and in
//! where the gain sits, and the rounding of a long cascade differs with them.
//! [`ButterworthDesign`] reproduces scipy 1.15's choices: its prototype
//! poles in its order, its frequency transforms and bilinear transform, and
//! `zpk2sos`'s `"nearest"` pairing (the poles closest to the unit circle in
//! the last section, each paired with its nearest zeros; the gain in the
//! first section). `sosfilt` and `lfilter` run scipy's recursions in scipy's
//! order of operations. Sections and filtered signals are bit-equal to
//! scipy's on `x86_64` Linux for every case of the fixture the tests hold them
//! to (`testdata/iir/filters.safetensors`, written by
//! `validation/tools/gen_caramel2_post_fixtures.py`); elsewhere a platform's
//! trigonometry may move the last bits.
//!
//! ## Discussion
//!
//! Caramel-2's release post-processes its audio with these filters: its
//! mastering high-passes at 72 Hz (order 2) and adds +1 dB at 2.7 kHz (a
//! peaking biquad, Q 0.8), and its best-of-N scorer band-passes candidates
//! to 80-3400 Hz and 150-3400 Hz (order 3), all at 48 kHz. The fixture
//! carries those designs among its cases.
//!
//! [`try_sos`]: ButterworthDesign::try_sos
//! [`sosfilt`]: SecondOrderSections::sosfilt
//! [`lfilter`]: BiquadCoefficients::lfilter
//! [`coefficients`]: RbjPeakingEq::coefficients

mod biquad;
mod butterworth;
mod sos;
mod zpk;

#[cfg(all(test, feature = "store"))]
mod scipy_test;

pub use biquad::*;
pub use butterworth::*;
pub use sos::*;
