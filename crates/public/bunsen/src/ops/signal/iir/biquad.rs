//! [`BiquadCoefficients`] with `lfilter`, and [`RbjPeakingEq`].

use alloc::{
    format,
    vec::Vec,
};
use core::f64::consts::PI;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;
use serde::{
    Deserialize,
    Serialize,
};

use super::sos::section_response;
use crate::errors::{
    BunsenResult,
    ConstraintError,
    WithOkOrPanic,
};

/// A biquad's coefficients, `b` over `a`, as scipy's `lfilter(b, a, x)` takes
/// them: unnormalized, `a[0]` any finite non-zero value.
///
/// ```text
/// H(z) = (b0 + b1 z^-1 + b2 z^-2) / (a0 + a1 z^-1 + a2 z^-2)
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BiquadCoefficients {
    /// The numerator, `[b0, b1, b2]`.
    b: [f64; 3],

    /// The denominator, `[a0, a1, a2]`.
    a: [f64; 3],
}

impl BiquadCoefficients {
    /// The biquad `b / a`.
    ///
    /// # Errors
    ///
    /// A [`ConstraintError`] when a coefficient is not finite or `a[0]` is
    /// zero.
    pub fn try_new(
        b: [f64; 3],
        a: [f64; 3],
    ) -> BunsenResult<Self> {
        const OWNER: &str = "BiquadCoefficients";
        for (name, values) in [("b", &b), ("a", &a)] {
            if let Some(i) = values.iter().position(|v| !v.is_finite()) {
                return Err(ConstraintError::out_of_range(
                    OWNER,
                    format!("{name}[{i}]"),
                    values[i],
                    "finite",
                )
                .into());
            }
        }
        if a[0] == 0.0 {
            return Err(ConstraintError::zero_or_empty(OWNER, "a[0]").into());
        }
        Ok(Self { b, a })
    }

    /// [`try_new`](Self::try_new), panicking on its error.
    ///
    /// # Panics
    ///
    /// Where [`try_new`](Self::try_new) errors.
    pub fn new(
        b: [f64; 3],
        a: [f64; 3],
    ) -> Self {
        Self::try_new(b, a).ok_or_panic()
    }

    /// The numerator, `[b0, b1, b2]`.
    pub fn b(&self) -> [f64; 3] {
        self.b
    }

    /// The denominator, `[a0, a1, a2]`.
    pub fn a(&self) -> [f64; 3] {
        self.a
    }

    /// `x` filtered from a zero initial state, in `f64`: scipy's `lfilter(b,
    /// a, x)` for three-tap `b` and `a`.
    ///
    /// The coefficients are first divided by `a0`; then direct form II
    /// transposed, with two state values `z0`, `z1`, for each sample:
    ///
    /// ```text
    /// y  = z0 + b0·x
    /// z0 = z1 + x·b1 - y·a1
    /// z1 = x·b2 - y·a2
    /// ```
    ///
    /// `f32` samples are widened first; the output is `f64`.
    pub fn lfilter<T: Copy + Into<f64>>(
        &self,
        x: &[T],
    ) -> Vec<f64> {
        let a0 = self.a[0];
        let b = self.b.map(|v| v / a0);
        let a = self.a.map(|v| v / a0);
        let (mut z0, mut z1) = (0.0f64, 0.0f64);
        x.iter()
            .map(|&sample| {
                let xn: f64 = sample.into();
                let y = z0 + b[0] * xn;
                z0 = z1 + xn * b[1] - y * a[1];
                z1 = xn * b[2] - y * a[2];
                y
            })
            .collect()
    }

    /// The gain `|H(e^{iω})|` at `frequency_hz`, `ω = 2π·f / rate`.
    pub fn magnitude_at(
        &self,
        frequency_hz: f64,
        sample_rate: f64,
    ) -> f64 {
        section_response(&self.b, &self.a, frequency_hz, sample_rate).abs()
    }
}

/// A peaking equalizer: `gain_db` of boost (or cut, when negative) centered on
/// `center_hz`, of bandwidth set by `q`; the Audio EQ Cookbook's (Robert
/// Bristow-Johnson's) peaking biquad.
///
/// At a sample rate `rate`, with `A = 10^(gain_db / 40)`, `w = 2π·center_hz /
/// rate` and `alpha = sin(w) / (2q)`:
///
/// ```text
/// b = [1 + alpha·A, -2·cos(w), 1 - alpha·A]
/// a = [1 + alpha/A, -2·cos(w), 1 - alpha/A]
/// ```
///
/// unnormalized, as the cookbook writes them and scipy's `lfilter` takes
/// them. The gain is `10^(gain_db / 20)` at the center and 1 at DC and at
/// the Nyquist frequency.
///
/// # References
///
/// - Robert Bristow-Johnson, *Cookbook formulae for audio EQ biquad filter
///   coefficients* (the W3C Audio EQ Cookbook).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RbjPeakingEq {
    /// The center frequency, in Hz.
    pub center_hz: f64,

    /// The gain at the center, in dB: positive boosts, negative cuts.
    pub gain_db: f64,

    /// The quality factor, `> 0`: higher is narrower.
    pub q: f64,
}

impl RbjPeakingEq {
    /// The biquad at `sample_rate`.
    ///
    /// # Errors
    ///
    /// A [`ConstraintError`] when the sample rate or `q` is not finite and
    /// positive, the gain is not finite, or the center is not inside `(0,
    /// rate / 2)`.
    pub fn try_coefficients(
        &self,
        sample_rate: f64,
    ) -> BunsenResult<BiquadCoefficients> {
        const OWNER: &str = "RbjPeakingEq";
        if !(sample_rate.is_finite() && sample_rate > 0.0) {
            return Err(ConstraintError::out_of_range(
                OWNER,
                "sample_rate",
                sample_rate,
                "> 0, finite",
            )
            .into());
        }
        if !(self.q.is_finite() && self.q > 0.0) {
            return Err(ConstraintError::out_of_range(OWNER, "q", self.q, "> 0, finite").into());
        }
        if !self.gain_db.is_finite() {
            return Err(
                ConstraintError::out_of_range(OWNER, "gain_db", self.gain_db, "finite").into(),
            );
        }
        let nyquist = sample_rate / 2.0;
        if !(self.center_hz > 0.0 && self.center_hz < nyquist) {
            return Err(ConstraintError::out_of_range(
                OWNER,
                "center_hz",
                self.center_hz,
                format!("(0, {nyquist}) (the Nyquist frequency at {sample_rate} Hz)"),
            )
            .into());
        }
        let w = 2.0 * PI * self.center_hz / sample_rate;
        let amplitude = 10.0f64.powf(self.gain_db / 40.0);
        let alpha = w.sin() / (2.0 * self.q);
        let mid = -2.0 * w.cos();
        BiquadCoefficients::try_new(
            [1.0 + alpha * amplitude, mid, 1.0 - alpha * amplitude],
            [1.0 + alpha / amplitude, mid, 1.0 - alpha / amplitude],
        )
    }

    /// [`try_coefficients`](Self::try_coefficients), panicking on its error.
    ///
    /// # Panics
    ///
    /// Where [`try_coefficients`](Self::try_coefficients) errors.
    pub fn coefficients(
        &self,
        sample_rate: f64,
    ) -> BiquadCoefficients {
        self.try_coefficients(sample_rate).ok_or_panic()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        errors::BunsenErrorCategory,
        ops::signal::iir::SecondOrderSections,
    };

    /// The peaking biquad's gain is `10^(gain_db / 20)` at its center and 1
    /// at DC and the Nyquist frequency, boosting or cutting.
    #[test]
    fn test_peaking_closed_form() {
        for (center, gain_db, q, rate) in [
            (2700.0, 1.0, 0.8, 48000.0),
            (1000.0, -6.0, 2.0, 16000.0),
            (100.0, 12.0, 0.5, 44100.0),
        ] {
            let peak = RbjPeakingEq {
                center_hz: center,
                gain_db,
                q,
            }
            .coefficients(rate);
            let at_center = peak.magnitude_at(center, rate);
            assert!(
                (at_center - 10.0f64.powf(gain_db / 20.0)).abs() < 1e-12,
                "{center} Hz {gain_db} dB: {at_center}"
            );
            for f in [0.0, rate / 2.0] {
                assert!((peak.magnitude_at(f, rate) - 1.0).abs() < 1e-12, "{f} Hz");
            }
        }
    }

    /// `lfilter` divides by `a0`: a one-pole `y[n] = x[n] + y[n-1] / 2`
    /// written with `a0 = 2` has the impulse response `2^-n`, exactly.
    #[test]
    fn test_lfilter_impulse_response() {
        let one_pole = BiquadCoefficients::new([2.0, 0.0, 0.0], [2.0, -1.0, 0.0]);
        let mut impulse = [0.0f32; 8];
        impulse[0] = 1.0;
        let expected: Vec<f64> = (0..8).map(|n| 0.5f64.powi(n)).collect();
        assert_eq!(one_pole.lfilter(&impulse), expected);
    }

    /// `lfilter` of a biquad is `sosfilt` of the same biquad normalized to
    /// `a0 = 1`, to the rounding of their association orders.
    #[test]
    fn test_lfilter_is_sosfilt() {
        let peak = RbjPeakingEq {
            center_hz: 2700.0,
            gain_db: 1.0,
            q: 0.8,
        }
        .coefficients(48000.0);
        let (b, a) = (peak.b(), peak.a());
        let section = SecondOrderSections::new(vec![[
            b[0] / a[0],
            b[1] / a[0],
            b[2] / a[0],
            1.0,
            a[1] / a[0],
            a[2] / a[0],
        ]]);
        let x: Vec<f64> = (0..512)
            .map(|i| ((i * 37 % 101) as f64 - 50.0) / 50.0)
            .collect();
        for (l, s) in peak.lfilter(&x).iter().zip(section.sosfilt(&x)) {
            assert!((l - s).abs() <= 1e-14, "{l} vs {s}");
        }
    }

    /// A zero `a0`, a non-finite coefficient, and a peaking setting outside
    /// its ranges are refused.
    #[test]
    fn test_refusals() {
        let e = BiquadCoefficients::try_new([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]).unwrap_err();
        assert!(e.to_string().contains("BiquadCoefficients.a[0]:"), "{e}");
        let e =
            BiquadCoefficients::try_new([1.0, f64::INFINITY, 0.0], [1.0, 0.0, 0.0]).unwrap_err();
        assert!(e.to_string().contains("BiquadCoefficients.b[1]:"), "{e}");
        let ok = RbjPeakingEq {
            center_hz: 1000.0,
            gain_db: 3.0,
            q: 1.0,
        };
        for (peak, rate, field) in [
            (ok, -1.0, "sample_rate"),
            (RbjPeakingEq { q: 0.0, ..ok }, 48000.0, "q"),
            (
                RbjPeakingEq {
                    gain_db: f64::NAN,
                    ..ok
                },
                48000.0,
                "gain_db",
            ),
            (
                RbjPeakingEq {
                    center_hz: 24000.0,
                    ..ok
                },
                48000.0,
                "center_hz",
            ),
        ] {
            let e = peak.try_coefficients(rate).unwrap_err();
            assert_eq!(e.category(), BunsenErrorCategory::Constraint);
            assert!(
                e.to_string().contains(&format!("RbjPeakingEq.{field}:")),
                "{e}"
            );
        }
    }
}
