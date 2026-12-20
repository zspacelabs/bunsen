//! # Speaker activity, and the diarizer seam.

use core::fmt::Debug;

use dyn_clone::DynClone;

use crate::errors::{
    BunsenResult,
    ConstraintError,
    Rule,
};

/// Per-frame speaker probabilities: `[frames, n_speakers]`, row-major.
///
/// Frame `i` covers samples `[start + i * frame_samples, start + (i + 1) *
/// frame_samples)` of its stream. Speaker `k` is the diarizer's `k`-th
/// speaker, numbered in the order it first heard them.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeakerActivity {
    /// The stream sample the first frame starts at.
    pub start: usize,

    /// The samples in one frame.
    pub frame_samples: usize,

    /// The speakers each frame scores.
    pub n_speakers: usize,

    /// `frames * n_speakers` probabilities, frame-major.
    pub probs: Vec<f32>,
}

impl SpeakerActivity {
    /// Activity with no frames, from `start`.
    pub fn empty(
        start: usize,
        frame_samples: usize,
        n_speakers: usize,
    ) -> Self {
        Self {
            start,
            frame_samples,
            n_speakers,
            probs: Vec::new(),
        }
    }

    /// Activity over `probs`.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause, if `frame_samples` or `n_speakers` is zero
    /// or `probs` is not a whole number of frames.
    pub fn try_new(
        start: usize,
        frame_samples: usize,
        n_speakers: usize,
        probs: Vec<f32>,
    ) -> BunsenResult<Self> {
        for (field, value) in [("frame_samples", frame_samples), ("n_speakers", n_speakers)] {
            if value == 0 {
                return Err(ConstraintError::zero_or_empty("SpeakerActivity", field).into());
            }
        }
        if !probs.len().is_multiple_of(n_speakers) {
            return Err(ConstraintError::new(
                "SpeakerActivity",
                "probs",
                Rule::NotMultiple {
                    value: probs.len(),
                    of: format!("n_speakers ({n_speakers})"),
                },
            )
            .into());
        }
        Ok(Self {
            start,
            frame_samples,
            n_speakers,
            probs,
        })
    }

    /// The frame count.
    pub fn frames(&self) -> usize {
        self.probs.len() / self.n_speakers.max(1)
    }

    /// Whether there are no frames.
    pub fn is_empty(&self) -> bool {
        self.probs.is_empty()
    }

    /// The stream sample one past the last frame.
    pub fn end(&self) -> usize {
        self.start + self.frames() * self.frame_samples
    }

    /// Frame `i`'s probabilities, one per speaker.
    ///
    /// # Panics
    /// If `i` is not a frame.
    pub fn frame(
        &self,
        i: usize,
    ) -> &[f32] {
        &self.probs[i * self.n_speakers..(i + 1) * self.n_speakers]
    }

    /// Appends `next`, which must follow these frames.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) if `next` does
    /// not start at [`end`](Self::end), or has another frame size or speaker
    /// count.
    pub fn append(
        &mut self,
        next: SpeakerActivity,
    ) -> BunsenResult<()> {
        if next.frame_samples != self.frame_samples || next.n_speakers != self.n_speakers {
            return Err(crate::errors::ConstraintError::new(
                "SpeakerActivity::append",
                "next",
                crate::errors::Rule::Relation {
                    lhs: (
                        "its frames".into(),
                        format!(
                            "{} samples over {} speakers",
                            next.frame_samples, next.n_speakers
                        ),
                    ),
                    op: "==",
                    rhs: (
                        "these".into(),
                        format!(
                            "{} samples over {} speakers",
                            self.frame_samples, self.n_speakers
                        ),
                    ),
                },
            )
            .into());
        }
        if !next.is_empty() && next.start != self.end() {
            return Err(crate::errors::ConstraintError::new(
                "SpeakerActivity::append",
                "next.start",
                crate::errors::Rule::Relation {
                    lhs: ("next.start".into(), next.start.to_string()),
                    op: "==",
                    rhs: ("the end of these".into(), self.end().to_string()),
                },
            )
            .into());
        }
        self.probs.extend(next.probs);
        Ok(())
    }

    /// The frames that overlap stream samples `[start, end)`.
    pub fn window(
        &self,
        start: usize,
        end: usize,
    ) -> SpeakerActivity {
        let f = self.frame_samples;
        let last = end
            .saturating_sub(self.start)
            .div_ceil(f)
            .min(self.frames());
        let first = (start.saturating_sub(self.start) / f).min(last);
        Self {
            start: self.start + first * f,
            frame_samples: f,
            n_speakers: self.n_speakers,
            probs: self.probs[first * self.n_speakers..last * self.n_speakers].to_vec(),
        }
    }

    /// Drops every frame that ends at or before stream sample `sample`.
    pub fn drop_before(
        &mut self,
        sample: usize,
    ) {
        let frames = (sample.saturating_sub(self.start) / self.frame_samples).min(self.frames());
        self.probs.drain(..frames * self.n_speakers);
        self.start += frames * self.frame_samples;
    }
}

/// A diarizer: per-frame speaker activity, which a
/// [`TurnFilter`](crate::kits::speech::diarization::TurnFilter) turns into
/// speaker turns, and an ASR driver attributes transcript segments with.
///
/// Shared and immutable; each stream opens its own
/// [`SpeakerActivityStream`] for its state.
pub trait SpeakerActivityModel: Debug + Send + Sync {
    /// The sample rate it runs at, in Hz.
    fn sample_rate(&self) -> usize;

    /// The samples in one output frame.
    fn frame_samples(&self) -> usize;

    /// The most speakers it tells apart.
    fn max_speakers(&self) -> usize;

    /// Opens a stream.
    ///
    /// # Errors
    /// As the model's stream state.
    fn try_new_stream(&self) -> BunsenResult<Box<dyn SpeakerActivityStream>>;
}

/// One stream's diarization state.
///
/// `Clone`, through [`DynClone`], because the contexts that hold one boxed
/// are.
pub trait SpeakerActivityStream: Debug + Send + Sync + DynClone {
    /// Takes samples in, following the samples of the previous call, and
    /// returns the frames they finalize, scored over the model's
    /// [`max_speakers`](SpeakerActivityModel::max_speakers).
    ///
    /// A frame is final once the model has seen all the audio it looks at:
    /// a diarizer with right context finalizes a frame some samples after
    /// its end. The frames returned over a stream are contiguous from sample
    /// 0, however the samples are split across calls.
    ///
    /// # Errors
    /// As the model.
    fn push(
        &mut self,
        samples: &[f32],
    ) -> BunsenResult<SpeakerActivity>;

    /// Ends the input, and returns the frames left, the last one covering the
    /// last sample.
    ///
    /// # Errors
    /// As the model.
    fn finish(&mut self) -> BunsenResult<SpeakerActivity>;
}

dyn_clone::clone_trait_object!(<> SpeakerActivityStream);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::testing::ErrorMatcher;

    fn activity(
        start: usize,
        frames: usize,
    ) -> SpeakerActivity {
        let probs = (0..frames * 2).map(|i| i as f32 / 100.0).collect();
        SpeakerActivity::try_new(start, 10, 2, probs).unwrap()
    }

    /// `SpeakerActivity` reports its frame count, its end sample and each
    /// frame's speaker row, and an empty one is empty.
    #[test]
    fn test_frames_and_ends() {
        let a = activity(30, 4);
        assert_eq!(a.frames(), 4);
        assert_eq!(a.end(), 70);
        assert_eq!(a.frame(1), [0.02, 0.03]);
        assert!(!a.is_empty());
        assert!(SpeakerActivity::empty(5, 10, 2).is_empty());
    }

    /// `SpeakerActivity::try_new` refuses as `Constraint` probabilities that
    /// are not whole frames, zero-sample frames and zero speakers.
    #[test]
    fn test_try_new_checks_its_shape() {
        ErrorMatcher::constraint().assert_err(&SpeakerActivity::try_new(0, 10, 2, vec![0.0; 3]));
        ErrorMatcher::constraint().assert_err(&SpeakerActivity::try_new(0, 0, 2, vec![]));
        ErrorMatcher::constraint().assert_err(&SpeakerActivity::try_new(0, 10, 0, vec![]));
    }

    /// `append` takes only activity that starts at the end and shares the frame
    /// size; an empty one is a no-op wherever it starts.
    #[test]
    fn test_append_must_follow() {
        let mut a = activity(0, 2);
        a.append(activity(20, 1)).unwrap();
        assert_eq!(a.frames(), 3);
        assert_eq!(a.end(), 30);

        ErrorMatcher::constraint().assert_err(&a.append(activity(40, 1)));
        let other = SpeakerActivity::try_new(30, 5, 2, vec![0.0; 2]).unwrap();
        ErrorMatcher::constraint().assert_err(&a.append(other));
        a.append(SpeakerActivity::empty(99, 10, 2)).unwrap();
        assert_eq!(a.frames(), 3);
    }

    /// `window` keeps every frame that overlaps the sample range, starting at
    /// the first one's start, and is empty past the end.
    #[test]
    fn test_window_takes_the_overlapping_frames() {
        let a = activity(30, 4);
        let w = a.window(45, 52);
        assert_eq!(w.start, 40);
        assert_eq!(w.frames(), 2);
        assert_eq!(w.frame(0), a.frame(1));
        assert!(a.window(70, 90).is_empty());
        assert_eq!(a.window(0, 1000), a);
    }

    /// `drop_before` keeps every frame that ends after the sample, moving the
    /// start to the first kept one; dropping everything leaves an empty
    /// activity at the old end.
    #[test]
    fn test_drop_before_keeps_frames_that_end_after() {
        let mut a = activity(0, 4);
        a.drop_before(25);
        assert_eq!(a.start, 20);
        assert_eq!(a.frames(), 2);
        assert_eq!(a.frame(0), [0.04, 0.05]);

        a.drop_before(1000);
        assert!(a.is_empty());
        assert_eq!(a.start, 40);
    }
}
