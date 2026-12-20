//! How the video depth driver windows a clip, and how it runs each window.

use alloc::{
    format,
    string::ToString,
    vec::Vec,
};

use burn::config::Config;

use crate::{
    errors::{
        BunsenError,
        BunsenResult,
        ConstraintError,
        Rule,
    },
    kits::images::depth::depth_anything::VIDEO_DEPTH_ANYTHING_FRAME_CHUNK,
};

/// The positions of a window whose inputs the next window re-feeds as its
/// first frames, in order: Video Depth Anything's (`KEYFRAMES`), for its
/// window of 32: two frames to align on (the first and the thirteenth), then
/// the last [`VIDEO_DEPTH_BLEND`].
pub const VIDEO_DEPTH_KEYFRAMES: [usize; 10] = [0, 12, 24, 25, 26, 27, 28, 29, 30, 31];

/// The frames two windows blend over: Video Depth Anything's
/// (`INTERP_LEN`).
pub const VIDEO_DEPTH_BLEND: usize = 8;

/// How the video depth driver windows a clip and runs each window: Video
/// Depth Anything's schedule by default (`infer_video_depth`'s settings,
/// for its window of 32 frames), and the frames per chunk of a window's
/// forward.
///
/// A window is the model's frames
/// ([`dense_frames`](crate::kits::images::support::dense::ImageDensePredictor::dense_frames)).
/// Its first [`overlap`](Self::overlap) inputs are the previous window's
/// inputs at the [`keyframes`](Self::keyframes) positions, the rest new
/// frames, so each window steps `frames - overlap` frames on. The first
/// `overlap - blend` keyframes are what a relative model's windows align on;
/// the last [`blend`](Self::blend) are the previous window's last frames,
/// which the two windows blend over.
#[derive(Config, Debug, PartialEq)]
pub struct VideoDepthConfig {
    /// The positions of a window whose inputs the next window re-feeds as
    /// its first frames, in order: the frames to align on, then the window's
    /// last [`blend`](Self::blend) positions.
    #[config(default = "VIDEO_DEPTH_KEYFRAMES.to_vec()")]
    pub keyframes: Vec<usize>,

    /// The frames two windows blend over, linearly from the earlier window's
    /// depth to the later's: at least 2.
    #[config(default = "VIDEO_DEPTH_BLEND")]
    pub blend: usize,

    /// The frames a window's backbone, reassemble and heads run at once
    /// ([`forward_dense_chunked`](crate::kits::images::support::dense::ImageDensePredictor::forward_dense_chunked)):
    /// at least 1. It bounds the memory a window takes and changes no
    /// answer.
    #[config(default = "VIDEO_DEPTH_ANYTHING_FRAME_CHUNK")]
    pub frame_chunk: usize,
}

/// The config's name, in its errors.
const OWNER: &str = "VideoDepthConfig";

impl VideoDepthConfig {
    /// The window's frames that the next window re-feeds: the
    /// [`keyframes`](Self::keyframes)' count.
    pub fn overlap(&self) -> usize {
        self.keyframes.len()
    }

    /// The keyframes a relative model's windows align on: all but the last
    /// [`blend`](Self::blend).
    pub fn align(&self) -> usize {
        self.overlap().saturating_sub(self.blend)
    }

    /// The frames each window steps on, for a window of `frames`:
    /// `frames - overlap`.
    pub fn step(
        &self,
        frames: usize,
    ) -> usize {
        frames.saturating_sub(self.overlap())
    }

    /// Checks the config against a window of `frames`.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause, for:
    /// - a [`frame_chunk`](Self::frame_chunk) of 0, or a [`blend`](Self::blend)
    ///   under 2;
    /// - no keyframe to align on: [`overlap`](Self::overlap) not above `blend`;
    /// - a window that steps fewer frames than it blends over:
    ///   [`step`](Self::step) under `blend` (each window's blended frames are
    ///   among its new ones);
    /// - a keyframe outside the window;
    /// - last keyframes other than the window's last `blend` positions, the
    ///   frames the next window blends.
    pub fn try_validate(
        &self,
        frames: usize,
    ) -> BunsenResult<()> {
        if self.frame_chunk == 0 {
            return Err(ConstraintError::zero_or_empty(OWNER, "frame_chunk").into());
        }
        if self.blend < 2 {
            return Err(ConstraintError::out_of_range(OWNER, "blend", self.blend, ">= 2").into());
        }
        let overlap = self.overlap();
        if overlap <= self.blend {
            return Err(relation(
                "keyframes",
                ("keyframes.len()", overlap),
                ">",
                ("blend", self.blend),
            ));
        }
        if frames < overlap + self.blend {
            return Err(relation(
                "keyframes",
                ("frames - keyframes.len()", frames.saturating_sub(overlap)),
                ">=",
                ("blend", self.blend),
            ));
        }
        if let Some((i, &k)) = self
            .keyframes
            .iter()
            .enumerate()
            .find(|(_, k)| **k >= frames)
        {
            return Err(ConstraintError::out_of_range(
                OWNER,
                format!("keyframes[{i}]"),
                k,
                format!("[0, {frames})"),
            )
            .into());
        }
        let last: Vec<usize> = (frames - self.blend..frames).collect();
        if self.keyframes[self.align()..] != last[..] {
            return Err(ConstraintError::custom(
                OWNER,
                "keyframes",
                format!(
                    "the last {} keyframes must be the window's last positions {last:?}, not {:?}",
                    self.blend,
                    &self.keyframes[self.align()..]
                ),
            )
            .into());
        }
        Ok(())
    }
}

/// A broken relation between two of the config's values.
fn relation(
    field: &'static str,
    lhs: (&str, usize),
    op: &'static str,
    rhs: (&str, usize),
) -> BunsenError {
    ConstraintError::new(
        OWNER,
        field,
        Rule::Relation {
            lhs: (lhs.0.to_string(), lhs.1.to_string()),
            op,
            rhs: (rhs.0.to_string(), rhs.1.to_string()),
        },
    )
    .into()
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::errors::testing::ErrorMatcher;

    /// The default is Video Depth Anything's schedule: 10 re-fed, 2 to align
    /// on, 8 blended, 22 a step for its 32 frames, in chunks of 4.
    #[test]
    fn test_the_default_is_upstreams() {
        let config = VideoDepthConfig::new();
        assert_eq!(
            config.keyframes,
            vec![0, 12, 24, 25, 26, 27, 28, 29, 30, 31]
        );
        assert_eq!(
            (
                config.overlap(),
                config.align(),
                config.blend,
                config.step(32)
            ),
            (10, 2, 8, 22)
        );
        assert_eq!(config.frame_chunk, 4);
        config.try_validate(32).unwrap();
    }

    /// A small schedule passes; each broken rule is a `Constraint` naming
    /// its field.
    #[test]
    fn test_validate_refusals() {
        let small = VideoDepthConfig::new()
            .with_keyframes(vec![0, 4, 5])
            .with_blend(2);
        small.try_validate(6).unwrap();
        assert_eq!(small.step(6), 3);

        ErrorMatcher::constraint()
            .message_contains("frame_chunk")
            .assert_err(&small.clone().with_frame_chunk(0).try_validate(6));
        ErrorMatcher::constraint()
            .message_contains("blend")
            .assert_err(
                &small
                    .clone()
                    .with_keyframes(vec![0, 5])
                    .with_blend(1)
                    .try_validate(6),
            );
        ErrorMatcher::constraint()
            .message_contains("keyframes.len() (2) must be > blend (2)")
            .assert_err(&small.clone().with_keyframes(vec![4, 5]).try_validate(6));
        ErrorMatcher::constraint()
            .message_contains("frames - keyframes.len() (1) must be >= blend (2)")
            .assert_err(&small.try_validate(4));
        ErrorMatcher::constraint()
            .message_contains("keyframes[0]")
            .assert_err(&small.clone().with_keyframes(vec![7, 4, 5]).try_validate(6));
        ErrorMatcher::constraint()
            .message_contains("last positions [4, 5]")
            .assert_err(&small.clone().with_keyframes(vec![0, 3, 5]).try_validate(6));
        ErrorMatcher::constraint().assert_err(&VideoDepthConfig::new().try_validate(33));
    }
}
