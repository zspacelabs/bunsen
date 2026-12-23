//! [`TtsAudioStage`]: each take's samples through a list of steps.

use alloc::{
    string::String,
    vec::Vec,
};

use burn::config::Config;
// `std` has these float methods inherently; `core` has them through `Float`.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

use super::{
    OpusRoundTrip,
    TtsStageNote,
};
use crate::{
    errors::{
        BunsenResult,
        ConstraintError,
        WithOkOrPanic,
    },
    ops::signal::{
        iir::{
            ButterworthDesign,
            RbjPeakingEq,
        },
        loudness::LimitedLoudnessNormalizer,
    },
};

/// One step of a [`TtsAudioStage`], over a take's samples in `f64`.
#[derive(Config, Debug, PartialEq)]
#[non_exhaustive]
pub enum TtsAudioStep {
    /// A Butterworth filter, designed at the take's rate
    /// ([`ButterworthDesign::try_sos`]) and run from rest
    /// ([`sosfilt`](crate::ops::signal::iir::SecondOrderSections::sosfilt)).
    Butterworth(ButterworthDesign),

    /// A peaking EQ, its biquad at the take's rate
    /// ([`RbjPeakingEq::try_coefficients`]) run from rest
    /// ([`lfilter`](crate::ops::signal::iir::BiquadCoefficients::lfilter)).
    PeakingEq(RbjPeakingEq),

    /// A round trip through the Opus codec, by an `ffmpeg` binary
    /// ([`OpusRoundTrip::try_apply`]): skipped, saying so, without the
    /// `ffmpeg` feature or with no `ffmpeg` on the `PATH`.
    OpusRoundTrip(OpusRoundTrip),

    /// Loudness normalization under a peak limiter
    /// ([`LimitedLoudnessNormalizer::try_normalize`]).
    Loudness(LimitedLoudnessNormalizer),
}

/// What a [`TtsAudioStep`] did with a take.
#[derive(Clone, Debug, PartialEq)]
pub enum TtsAudioStepOutput {
    /// The take, through the step.
    Applied(Vec<f64>),

    /// The step did not run, and why: the take passes on as it was.
    Skipped(String),
}

impl TtsAudioStep {
    /// Checks the step's settings at `sample_rate`, without running it.
    ///
    /// # Errors
    /// The step's, as its design, normalizer or round trip refuses its
    /// settings or the rate.
    pub fn try_check(
        &self,
        sample_rate: u32,
    ) -> BunsenResult<()> {
        let rate = f64::from(sample_rate);
        match self {
            Self::Butterworth(design) => design.try_sos(rate).map(|_| ()),
            Self::PeakingEq(eq) => eq.try_coefficients(rate).map(|_| ()),
            Self::OpusRoundTrip(opus) => opus.try_check(sample_rate),
            Self::Loudness(normalizer) => normalizer.try_normalize(&[], rate).map(|_| ()),
        }
    }

    /// `samples` (mono, at `sample_rate`) through the step, or why it was
    /// skipped.
    ///
    /// # Errors
    /// The step's, as its design, normalizer or round trip refuses its
    /// settings or the rate, or the round trip fails.
    pub fn try_apply(
        &self,
        samples: &[f64],
        sample_rate: u32,
    ) -> BunsenResult<TtsAudioStepOutput> {
        let rate = f64::from(sample_rate);
        Ok(TtsAudioStepOutput::Applied(match self {
            Self::Butterworth(design) => design.try_sos(rate)?.sosfilt(samples),
            Self::PeakingEq(eq) => eq.try_coefficients(rate)?.lfilter(samples),
            Self::OpusRoundTrip(opus) => return opus.try_apply(samples, sample_rate),
            Self::Loudness(normalizer) => normalizer.try_normalize(samples, rate)?.samples,
        }))
    }

    /// [`try_apply`](Self::try_apply), panicking on its error.
    ///
    /// # Panics
    /// Where [`try_apply`](Self::try_apply) errors.
    pub fn apply(
        &self,
        samples: &[f64],
        sample_rate: u32,
    ) -> TtsAudioStepOutput {
        self.try_apply(samples, sample_rate).ok_or_panic()
    }
}

/// A take through a [`TtsAudioStage`]: its samples, and what the stage said
/// (a step it skipped).
#[derive(Clone, Debug, PartialEq)]
pub struct TtsAudioStageOutput {
    /// The take's samples, through the stage.
    pub samples: Vec<f32>,

    /// What the stage said, in step order.
    pub notes: Vec<TtsStageNote>,
}

/// A driver audio stage: each take's samples, as the engine renders them,
/// through [`steps`](Self::steps) in order, before the takes are joined
/// ([`TtsDriverConfig::master`](super::TtsDriverConfig::master)). A
/// release's mastering is one: its filters, a codec round trip, and its
/// loudness normalization.
///
/// [`try_apply`](Self::try_apply) widens the samples to `f64`, runs each
/// step over the whole take, and rounds the result to `f32`; a take whose
/// peak (its largest `|sample|`) is under [`min_peak`](Self::min_peak) is
/// returned as it is. A step that cannot run where it is (an
/// [`OpusRoundTrip`] with no `ffmpeg`) is skipped, the take passing on as it
/// was, and the output's notes say so. The steps hold no state between
/// takes: each take is filtered from rest. A stream is not mastered: a step
/// such as the loudness normalization needs the whole take
/// ([`TtsDriver::stream`](super::TtsDriver::stream) says so in a note).
#[derive(Config, Debug, PartialEq)]
pub struct TtsAudioStage {
    /// Its name, for notes and reports.
    pub name: String,

    /// The steps, in order.
    pub steps: Vec<TtsAudioStep>,

    /// A take whose peak is under this is returned as it is, `>= 0`: near
    /// silence is left alone. At 0 every take runs through the steps.
    #[config(default = 0.0)]
    pub min_peak: f64,
}

impl TtsAudioStage {
    /// Checks the stage at `sample_rate`: `min_peak`, and each step's
    /// settings at the rate ([`TtsAudioStep::try_check`]), before any take
    /// runs through it.
    ///
    /// # Errors
    /// A [`ConstraintError`] for a `min_peak` that is negative or not
    /// finite; a step's, as [`TtsAudioStep::try_check`] raises it.
    pub fn try_check(
        &self,
        sample_rate: u32,
    ) -> BunsenResult<()> {
        self.check_min_peak()?;
        for step in &self.steps {
            step.try_check(sample_rate)?;
        }
        Ok(())
    }

    /// Refuses a `min_peak` that is negative or not finite.
    fn check_min_peak(&self) -> BunsenResult<()> {
        if !(self.min_peak.is_finite() && self.min_peak >= 0.0) {
            return Err(ConstraintError::out_of_range(
                "TtsAudioStage",
                "min_peak",
                self.min_peak,
                ">= 0, finite",
            )
            .into());
        }
        Ok(())
    }

    /// A take's `samples` (mono, at `sample_rate`) through the stage, and
    /// its notes; see the type's docs.
    ///
    /// # Errors
    /// As [`try_check`](Self::try_check) refuses the stage at the rate; as a
    /// step fails ([`TtsAudioStep::try_apply`]).
    pub fn try_apply(
        &self,
        samples: &[f32],
        sample_rate: u32,
    ) -> BunsenResult<TtsAudioStageOutput> {
        self.check_min_peak()?;
        let peak = samples
            .iter()
            .fold(0.0f64, |m, &v| m.max(f64::from(v).abs()));
        let mut notes = Vec::new();
        if peak < self.min_peak {
            return Ok(TtsAudioStageOutput {
                samples: samples.to_vec(),
                notes,
            });
        }
        let mut x: Vec<f64> = samples.iter().map(|&v| f64::from(v)).collect();
        for step in &self.steps {
            match step.try_apply(&x, sample_rate)? {
                TtsAudioStepOutput::Applied(y) => x = y,
                TtsAudioStepOutput::Skipped(note) => notes.push(TtsStageNote {
                    stage: self.name.clone(),
                    note,
                }),
            }
        }
        Ok(TtsAudioStageOutput {
            samples: x.into_iter().map(|v| v as f32).collect(),
            notes,
        })
    }

    /// [`try_apply`](Self::try_apply), panicking on its error.
    ///
    /// # Panics
    /// Where [`try_apply`](Self::try_apply) errors.
    pub fn apply(
        &self,
        samples: &[f32],
        sample_rate: u32,
    ) -> TtsAudioStageOutput {
        self.try_apply(samples, sample_rate).ok_or_panic()
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::errors::testing::ErrorMatcher;

    /// A stage of a low-pass and a cut, at 8 kHz.
    fn stage() -> TtsAudioStage {
        TtsAudioStage::new(
            "test".into(),
            vec![
                TtsAudioStep::Butterworth(ButterworthDesign::low_pass(2, 1000.0)),
                TtsAudioStep::PeakingEq(RbjPeakingEq {
                    center_hz: 500.0,
                    gain_db: -6.0,
                    q: 1.0,
                }),
            ],
        )
    }

    /// The steps run in order over the take in `f64`, then round to `f32`.
    #[test]
    fn test_steps_in_order() {
        let x: Vec<f32> = (0..64)
            .map(|n| ((n * 7) % 13) as f32 / 13.0 - 0.5)
            .collect();
        let wide: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        let low = ButterworthDesign::low_pass(2, 1000.0).sos(8000.0);
        let cut = RbjPeakingEq {
            center_hz: 500.0,
            gain_db: -6.0,
            q: 1.0,
        }
        .coefficients(8000.0);
        let want: Vec<f32> = cut
            .lfilter(&low.sosfilt(&wide))
            .into_iter()
            .map(|v| v as f32)
            .collect();
        assert_eq!(stage().apply(&x, 8000).samples, want);
        assert_eq!(
            TtsAudioStage::new("none".into(), Vec::new())
                .apply(&x, 8000)
                .samples,
            x
        );
        assert!(stage().apply(&[], 8000).samples.is_empty());
    }

    /// A take whose peak is under `min_peak` is returned as it is; one at
    /// it runs through the steps.
    #[test]
    fn test_min_peak() {
        let stage = stage().with_min_peak(0.5);
        let quiet = [0.1f32, -0.49, 0.2];
        assert_eq!(stage.apply(&quiet, 8000).samples, quiet);
        let at = [0.1f32, -0.5, 0.2];
        assert_ne!(stage.apply(&at, 8000).samples, at);
    }

    /// A stage is checked at the rate: a cut-off past Nyquist, or a
    /// `min_peak` that is negative or not finite, is refused.
    #[test]
    fn test_check() {
        stage().try_check(8000).unwrap();
        ErrorMatcher::constraint()
            .constraint_on("ButterworthDesign", "band.cutoff_hz")
            .assert_err(&stage().try_check(1000));
        ErrorMatcher::constraint().assert_err(&stage().try_apply(&[0.5], 1000));
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            ErrorMatcher::constraint()
                .constraint_on("TtsAudioStage", "min_peak")
                .assert_err(&stage().with_min_peak(bad).try_check(8000));
        }
    }

    /// A step that cannot run where it is is skipped: the take passes on as
    /// it was, and the output says so, once per step. Without the `ffmpeg`
    /// feature the Opus round trip is one.
    #[cfg(not(feature = "ffmpeg"))]
    #[test]
    fn test_skipped_step_is_noted() {
        let x: Vec<f32> = (0..64)
            .map(|n| ((n * 5) % 11) as f32 / 11.0 - 0.5)
            .collect();
        let mut with_opus = stage();
        with_opus
            .steps
            .insert(1, TtsAudioStep::OpusRoundTrip(OpusRoundTrip::new()));
        let out = with_opus.apply(&x, 8000);
        assert_eq!(out.samples, stage().apply(&x, 8000).samples);
        assert_eq!(out.notes.len(), 1);
        assert_eq!(out.notes[0].stage, "test");
        assert!(
            out.notes[0].note.contains("without its `ffmpeg` feature"),
            "{:?}",
            out.notes
        );
        assert!(stage().apply(&x, 8000).notes.is_empty());
    }

    /// An Opus round trip is checked at the rate with the rest: a rate
    /// libopus resamples is refused, whether or not it can run.
    #[test]
    fn test_opus_step_checked_at_the_rate() {
        let opus = TtsAudioStage::new(
            "opus".into(),
            vec![TtsAudioStep::OpusRoundTrip(OpusRoundTrip::new())],
        );
        opus.try_check(48_000).unwrap();
        ErrorMatcher::constraint()
            .constraint_on("OpusRoundTrip", "sample_rate")
            .assert_err(&opus.try_check(44_100));
    }

    /// A stage round-trips through its config's JSON.
    #[test]
    fn test_config_round_trip() {
        let stage = stage().with_min_peak(0.001);
        let json = serde_json::to_string(&stage).unwrap();
        assert_eq!(serde_json::from_str::<TtsAudioStage>(&json).unwrap(), stage);
    }
}
