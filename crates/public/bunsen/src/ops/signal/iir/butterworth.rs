//! [`ButterworthDesign`]: Butterworth designs to second-order sections.

use alloc::format;
use core::f64::consts::PI;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;
use serde::{
    Deserialize,
    Serialize,
};

use super::{
    SecondOrderSections,
    zpk::ZerosPolesGain,
};
use crate::errors::{
    BunsenResult,
    ConstraintError,
    Rule,
    WithOkOrPanic,
};

/// The band an IIR filter passes, by its cut-off frequencies in Hz.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum IirBand {
    /// Passes below `cutoff_hz` (scipy's `btype="lowpass"`).
    LowPass {
        /// The cut-off, in Hz.
        cutoff_hz: f64,
    },

    /// Passes above `cutoff_hz` (scipy's `btype="highpass"`).
    HighPass {
        /// The cut-off, in Hz.
        cutoff_hz: f64,
    },

    /// Passes between `low_hz` and `high_hz` (scipy's `btype="bandpass"`).
    BandPass {
        /// The lower cut-off, in Hz.
        low_hz: f64,

        /// The upper cut-off, in Hz.
        high_hz: f64,
    },
}

/// A digital Butterworth filter: its order and band, designed at a sample
/// rate into [`SecondOrderSections`] by [`try_sos`](Self::try_sos).
///
/// The design is scipy's `butter(order, cutoff, btype, fs=rate,
/// output="sos")`, step for step:
///
/// 1. the analog low-pass prototype of `order` (`buttap`): poles on the left
///    half of the unit circle, no zeros;
/// 2. the cut-offs pre-warped for the bilinear transform at `fs = 2`: `w =
///    4·tan(π·f / rate)`;
/// 3. the prototype moved to the band (`lp2lp_zpk`, `lp2hp_zpk`, or `lp2bp_zpk`
///    at the center `sqrt(w_low·w_high)` and width `w_high - w_low`);
/// 4. the bilinear transform (`bilinear_zpk`);
/// 5. the roots paired into sections (`zpk2sos`, `pairing="nearest"`): the
///    poles nearest the unit circle in the last section, the gain in the first.
///
/// The response is maximally flat in the pass band and `1/√2` (-3 dB) at
/// each cut-off. A low- or high-pass of order `N` has `ceil(N / 2)`
/// sections; a band-pass of order `N` is of order `2N`, `N` sections.
///
/// The sections are scipy 1.15.3's: bit-equal on `x86_64` Linux for every
/// case of `testdata/iir/filters.safetensors`
/// (`validation/tools/gen_caramel2_post_fixtures.py`); elsewhere a platform's
/// `sin`, `cos` and `tan`, or numpy's fused complex products, may move the
/// last bits.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ButterworthDesign {
    /// The filter order, `N >= 1`.
    pub order: usize,

    /// The band.
    pub band: IirBand,
}

impl ButterworthDesign {
    /// A low-pass of `order` with its cut-off at `cutoff_hz`.
    pub fn low_pass(
        order: usize,
        cutoff_hz: f64,
    ) -> Self {
        Self {
            order,
            band: IirBand::LowPass { cutoff_hz },
        }
    }

    /// A high-pass of `order` with its cut-off at `cutoff_hz`.
    pub fn high_pass(
        order: usize,
        cutoff_hz: f64,
    ) -> Self {
        Self {
            order,
            band: IirBand::HighPass { cutoff_hz },
        }
    }

    /// A band-pass of `order` between `low_hz` and `high_hz`.
    pub fn band_pass(
        order: usize,
        low_hz: f64,
        high_hz: f64,
    ) -> Self {
        Self {
            order,
            band: IirBand::BandPass { low_hz, high_hz },
        }
    }

    /// The filter at `sample_rate`, as second-order sections in scipy's
    /// layout and order.
    ///
    /// # Errors
    ///
    /// A [`ConstraintError`] when the order is zero, the sample rate is not
    /// finite and positive, a cut-off is not inside `(0, rate / 2)`, or a
    /// band's lower cut-off is not below its upper.
    pub fn try_sos(
        &self,
        sample_rate: f64,
    ) -> BunsenResult<SecondOrderSections> {
        const OWNER: &str = "ButterworthDesign";
        if self.order == 0 {
            return Err(ConstraintError::zero_or_empty(OWNER, "order").into());
        }
        if !(sample_rate.is_finite() && sample_rate > 0.0) {
            return Err(ConstraintError::out_of_range(
                OWNER,
                "sample_rate",
                sample_rate,
                "> 0, finite",
            )
            .into());
        }
        let nyquist = sample_rate / 2.0;
        let check_cutoff = |field: &'static str, hz: f64| -> BunsenResult<()> {
            if hz > 0.0 && hz < nyquist {
                Ok(())
            } else {
                Err(ConstraintError::out_of_range(
                    OWNER,
                    field,
                    hz,
                    format!("(0, {nyquist}) (the Nyquist frequency at {sample_rate} Hz)"),
                )
                .into())
            }
        };
        // Pre-warped for the bilinear transform at `fs = 2`, as scipy's
        // `iirfilter` normalizes to Nyquist and then warps.
        let warp = |hz: f64| {
            let wn = hz / nyquist;
            2.0 * 2.0 * (PI * wn / 2.0).tan()
        };
        let prototype = ZerosPolesGain::butterworth_prototype(self.order);
        let analog = match self.band {
            IirBand::LowPass { cutoff_hz } => {
                check_cutoff("band.cutoff_hz", cutoff_hz)?;
                prototype.low_pass_to_low_pass(warp(cutoff_hz))
            }
            IirBand::HighPass { cutoff_hz } => {
                check_cutoff("band.cutoff_hz", cutoff_hz)?;
                prototype.low_pass_to_high_pass(warp(cutoff_hz))
            }
            IirBand::BandPass { low_hz, high_hz } => {
                check_cutoff("band.low_hz", low_hz)?;
                check_cutoff("band.high_hz", high_hz)?;
                if low_hz >= high_hz {
                    return Err(ConstraintError::new(
                        OWNER,
                        "band",
                        Rule::Relation {
                            lhs: ("low_hz".into(), format!("{low_hz}")),
                            op: "<",
                            rhs: ("high_hz".into(), format!("{high_hz}")),
                        },
                    )
                    .into());
                }
                let (low, high) = (warp(low_hz), warp(high_hz));
                prototype.low_pass_to_band_pass((low * high).sqrt(), high - low)
            }
        };
        Ok(SecondOrderSections::new(
            analog.bilinear(2.0).into_sections(),
        ))
    }

    /// [`try_sos`](Self::try_sos), panicking on its error.
    ///
    /// # Panics
    ///
    /// Where [`try_sos`](Self::try_sos) errors.
    pub fn sos(
        &self,
        sample_rate: f64,
    ) -> SecondOrderSections {
        self.try_sos(sample_rate).ok_or_panic()
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::FRAC_1_SQRT_2;

    use super::*;
    use crate::errors::BunsenErrorCategory;

    /// The digital frequency a band-pass's gain peaks at: the pre-warped
    /// geometric center, warped back.
    fn band_center(
        low_hz: f64,
        high_hz: f64,
        rate: f64,
    ) -> f64 {
        let warp = |hz: f64| (PI * hz / rate).tan();
        rate / PI * (warp(low_hz) * warp(high_hz)).sqrt().atan()
    }

    /// The most a closed-form gain may stray. The low cut-offs (72 Hz at
    /// 48 kHz) put the poles within about 1e-2 of `z = 1`, where the sum of
    /// a section's coefficients cancels. Measured (2026-12-23): 3.8e-12, an
    /// 8th-order high-pass at 72 Hz / 48 kHz.
    const GAIN_ABS: f64 = 1e-10;

    fn assert_gain(
        what: &str,
        actual: f64,
        expected: f64,
    ) {
        assert!(
            (actual - expected).abs() <= GAIN_ABS,
            "{what}: gain {actual}, not {expected}"
        );
    }

    /// A low-pass passes DC, stops the Nyquist frequency, and is 1/√2 (-3
    /// dB) at its cut-off, at every order; `ceil(N / 2)` sections.
    #[test]
    fn test_low_pass_closed_form() {
        for order in 1..=8 {
            for (cutoff, rate) in [(72.0, 48000.0), (1000.0, 16000.0), (7000.0, 16000.0)] {
                let sos = ButterworthDesign::low_pass(order, cutoff).sos(rate);
                let what = format!("low-pass {order} at {cutoff} / {rate}");
                assert_eq!(sos.len(), order.div_ceil(2), "{what}");
                assert_gain(&what, sos.magnitude_at(0.0, rate), 1.0);
                assert_gain(&what, sos.magnitude_at(rate / 2.0, rate), 0.0);
                assert_gain(&what, sos.magnitude_at(cutoff, rate), FRAC_1_SQRT_2);
            }
        }
    }

    /// A high-pass stops DC, passes the Nyquist frequency, and is 1/√2 at
    /// its cut-off.
    #[test]
    fn test_high_pass_closed_form() {
        for order in 1..=8 {
            for (cutoff, rate) in [(72.0, 48000.0), (300.0, 24000.0), (7000.0, 16000.0)] {
                let sos = ButterworthDesign::high_pass(order, cutoff).sos(rate);
                let what = format!("high-pass {order} at {cutoff} / {rate}");
                assert_eq!(sos.len(), order.div_ceil(2), "{what}");
                assert_gain(&what, sos.magnitude_at(0.0, rate), 0.0);
                assert_gain(&what, sos.magnitude_at(rate / 2.0, rate), 1.0);
                assert_gain(&what, sos.magnitude_at(cutoff, rate), FRAC_1_SQRT_2);
            }
        }
    }

    /// A band-pass of order `N` has `N` sections; it stops DC and the
    /// Nyquist frequency, is 1/√2 at both cut-offs and 1 at its warped
    /// center.
    #[test]
    fn test_band_pass_closed_form() {
        for order in 1..=6 {
            for (low, high, rate) in [
                (80.0, 3400.0, 48000.0),
                (1000.0, 1200.0, 48000.0),
                (300.0, 7000.0, 16000.0),
            ] {
                let sos = ButterworthDesign::band_pass(order, low, high).sos(rate);
                let what = format!("band-pass {order} at {low}-{high} / {rate}");
                assert_eq!(sos.len(), order, "{what}");
                assert_gain(&what, sos.magnitude_at(0.0, rate), 0.0);
                assert_gain(&what, sos.magnitude_at(rate / 2.0, rate), 0.0);
                assert_gain(&what, sos.magnitude_at(low, rate), FRAC_1_SQRT_2);
                assert_gain(&what, sos.magnitude_at(high, rate), FRAC_1_SQRT_2);
                assert_gain(
                    &what,
                    sos.magnitude_at(band_center(low, high, rate), rate),
                    1.0,
                );
            }
        }
    }

    /// A design is a value: it round-trips through serde.
    #[test]
    fn test_serde_round_trip() {
        for design in [
            ButterworthDesign::low_pass(4, 3000.0),
            ButterworthDesign::high_pass(2, 72.0),
            ButterworthDesign::band_pass(3, 80.0, 3400.0),
        ] {
            let json = serde_json::to_string(&design).unwrap();
            assert_eq!(
                serde_json::from_str::<ButterworthDesign>(&json).unwrap(),
                design
            );
        }
    }

    /// A zero order, a bad rate, a cut-off outside `(0, Nyquist)` and an
    /// inverted band are refused.
    #[test]
    fn test_refusals() {
        for (design, rate, field) in [
            (ButterworthDesign::low_pass(0, 100.0), 48000.0, "order"),
            (ButterworthDesign::low_pass(2, 100.0), 0.0, "sample_rate"),
            (
                ButterworthDesign::low_pass(2, 100.0),
                f64::NAN,
                "sample_rate",
            ),
            (
                ButterworthDesign::low_pass(2, 0.0),
                48000.0,
                "band.cutoff_hz",
            ),
            (
                ButterworthDesign::high_pass(2, 24000.0),
                48000.0,
                "band.cutoff_hz",
            ),
            (
                ButterworthDesign::band_pass(2, -1.0, 100.0),
                48000.0,
                "band.low_hz",
            ),
            (
                ButterworthDesign::band_pass(2, 100.0, 30000.0),
                48000.0,
                "band.high_hz",
            ),
            (
                ButterworthDesign::band_pass(2, 300.0, 300.0),
                48000.0,
                "band",
            ),
        ] {
            let e = design.try_sos(rate).unwrap_err();
            assert_eq!(e.category(), BunsenErrorCategory::Constraint, "{design:?}");
            assert!(
                e.to_string()
                    .contains(&format!("ButterworthDesign.{field}:")),
                "{design:?} at {rate}: {e}"
            );
        }
    }
}
