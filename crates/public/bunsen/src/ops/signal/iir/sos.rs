//! [`SecondOrderSections`]: a cascade of biquads, and `sosfilt` over it.

use alloc::{
    format,
    vec,
    vec::Vec,
};
use core::f64::consts::PI;

// `std` has these float methods inherently; `core` has them through `Float`.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

use super::zpk::ComplexF64;
use crate::errors::{
    BunsenResult,
    ConstraintError,
    WithOkOrPanic,
};

/// A digital IIR filter as a cascade of second-order sections, in scipy's
/// `sos` layout: one row `[b0, b1, b2, a0, a1, a2]` per section, `a0 = 1`,
/// section `s` computing
///
/// ```text
/// H_s(z) = (b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 + a2 z^-2)
/// ```
///
/// and the filter their product, applied first section first.
///
/// The sections are host-side `f64`, as scipy keeps them;
/// [`ButterworthDesign`](super::ButterworthDesign) designs them in scipy's
/// order.
#[derive(Clone, Debug, PartialEq)]
pub struct SecondOrderSections {
    /// The sections, `[b0, b1, b2, 1, a1, a2]` each.
    sections: Vec<[f64; 6]>,
}

impl SecondOrderSections {
    /// The cascade of `sections`, each `[b0, b1, b2, a0, a1, a2]`.
    ///
    /// # Errors
    ///
    /// A [`ConstraintError`] when there are no sections, a coefficient is
    /// not finite, or a section's `a0` is not 1 (scipy's `sosfilt` rule).
    pub fn try_new(sections: Vec<[f64; 6]>) -> BunsenResult<Self> {
        const OWNER: &str = "SecondOrderSections";
        if sections.is_empty() {
            return Err(ConstraintError::zero_or_empty(OWNER, "sections").into());
        }
        for (s, section) in sections.iter().enumerate() {
            if let Some(c) = section.iter().position(|v| !v.is_finite()) {
                return Err(ConstraintError::out_of_range(
                    OWNER,
                    format!("sections[{s}][{c}]"),
                    section[c],
                    "finite",
                )
                .into());
            }
            if section[3] != 1.0 {
                return Err(ConstraintError::out_of_range(
                    OWNER,
                    format!("sections[{s}][3]"),
                    section[3],
                    "== 1 (a0)",
                )
                .into());
            }
        }
        Ok(Self { sections })
    }

    /// [`try_new`](Self::try_new), panicking on its error.
    ///
    /// # Panics
    ///
    /// Where [`try_new`](Self::try_new) errors.
    pub fn new(sections: Vec<[f64; 6]>) -> Self {
        Self::try_new(sections).ok_or_panic()
    }

    /// The sections, `[b0, b1, b2, 1, a1, a2]` each.
    pub fn sections(&self) -> &[[f64; 6]] {
        &self.sections
    }

    /// The number of sections.
    pub fn len(&self) -> usize {
        self.sections.len()
    }

    /// Whether there are no sections (never, for a built cascade).
    pub fn is_empty(&self) -> bool {
        self.sections.is_empty()
    }

    /// `x` filtered by the cascade from a zero initial state, in `f64`:
    /// scipy's `sosfilt(sos, x)`.
    ///
    /// Each section runs in direct form II transposed, with two state values
    /// `z0`, `z1`; for each sample, through each section in turn:
    ///
    /// ```text
    /// y  = b0·x + z0
    /// z0 = b1·x - a1·y + z1
    /// z1 = b2·x - a2·y
    /// ```
    ///
    /// `f32` samples are widened first, as scipy computes in the result type
    /// of `f64` sections and the samples; the output is `f64`.
    pub fn sosfilt<T: Copy + Into<f64>>(
        &self,
        x: &[T],
    ) -> Vec<f64> {
        let mut state = vec![[0.0f64; 2]; self.sections.len()];
        x.iter()
            .map(|&sample| {
                let mut x_cur: f64 = sample.into();
                for (s, zi) in self.sections.iter().zip(state.iter_mut()) {
                    let x_new = s[0] * x_cur + zi[0];
                    zi[0] = s[1] * x_cur - s[4] * x_new + zi[1];
                    zi[1] = s[2] * x_cur - s[5] * x_new;
                    x_cur = x_new;
                }
                x_cur
            })
            .collect()
    }

    /// The cascade's gain `|H(e^{iω})|` at `frequency_hz`, `ω = 2π·f / rate`.
    pub fn magnitude_at(
        &self,
        frequency_hz: f64,
        sample_rate: f64,
    ) -> f64 {
        self.sections
            .iter()
            .map(|s| {
                section_response(
                    &[s[0], s[1], s[2]],
                    &[s[3], s[4], s[5]],
                    frequency_hz,
                    sample_rate,
                )
                .abs()
            })
            .product()
    }
}

/// One biquad's response `H(e^{iω})`, `ω = 2π·f / rate`, as `b(e^{-iω}) /
/// a(e^{-iω})`.
pub(super) fn section_response(
    b: &[f64; 3],
    a: &[f64; 3],
    frequency_hz: f64,
    sample_rate: f64,
) -> ComplexF64 {
    let w = 2.0 * PI * frequency_hz / sample_rate;
    let z1 = ComplexF64::cis(-w);
    let z2 = ComplexF64::cis(-2.0 * w);
    let poly = |c: &[f64; 3]| {
        ComplexF64::real(c[0]) + ComplexF64::real(c[1]) * z1 + ComplexF64::real(c[2]) * z2
    };
    poly(b) / poly(a)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pass-through section returns its input; a first-order section
    /// `y[n] = x[n] + y[n-1] / 2` has the impulse response `2^-n`; two
    /// sections compose.
    #[test]
    fn test_sosfilt_impulse_responses() {
        let x: Vec<f64> = (0..16).map(|i| (i as f64 * 0.3).sin()).collect();
        let identity = SecondOrderSections::new(vec![[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]]);
        assert_eq!(identity.sosfilt(&x), x);

        let mut impulse = [0.0f32; 8];
        impulse[0] = 1.0;
        let one_pole = [1.0, 0.0, 0.0, 1.0, -0.5, 0.0];
        let expected: Vec<f64> = (0..8).map(|n| 0.5f64.powi(n)).collect();
        assert_eq!(
            SecondOrderSections::new(vec![one_pole]).sosfilt(&impulse),
            expected
        );
        // `(1 - z^-1/2)^-2`: the impulse response is `(n + 1) 2^-n`.
        let twice = SecondOrderSections::new(vec![one_pole, one_pole]);
        let expected: Vec<f64> = (0..8).map(|n| (n + 1) as f64 * 0.5f64.powi(n)).collect();
        assert_eq!(twice.sosfilt(&impulse), expected);
    }

    /// No sections, a non-finite coefficient, or `a0 != 1` are refused.
    #[test]
    fn test_refusals() {
        let e = SecondOrderSections::try_new(Vec::new()).unwrap_err();
        assert!(
            e.to_string().contains("SecondOrderSections.sections:"),
            "{e}"
        );
        let e = SecondOrderSections::try_new(vec![
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 2.0, 0.0, 0.0],
        ])
        .unwrap_err();
        assert!(
            e.to_string()
                .contains("SecondOrderSections.sections[1][3]:"),
            "{e}"
        );
        let e =
            SecondOrderSections::try_new(vec![[1.0, f64::NAN, 0.0, 1.0, 0.0, 0.0]]).unwrap_err();
        assert!(
            e.to_string()
                .contains("SecondOrderSections.sections[0][1]:"),
            "{e}"
        );
    }
}
