//! [`VideoDepthMode`]: how a video depth model runs over a clip.

use bunsen::{
    errors::{
        BunsenBlame,
        BunsenError,
        BunsenResult,
    },
    kits::images::{
        depth::{
            depth_anything::VIDEO_DEPTH_ANYTHING_FRAME_CHUNK,
            driver::{
                DepthMap,
                video::{
                    VideoDepthConfig,
                    VideoDepthStreamConfig,
                    try_estimate_video_depth_frames,
                    try_stream_video_depth_frames,
                },
            },
        },
        support::{
            card::ImageModelCard,
            dense::ImageDensePredictor,
            frames::ImageFrameSource,
        },
    },
};
use burn::tensor::Device;
use serde::Serialize;

use crate::video::LiveBlockShape;

/// The depth maps a video depth run yields, one per frame, in order.
pub type VideoDepthMaps<'a> = Box<dyn Iterator<Item = BunsenResult<DepthMap>> + 'a>;

/// How a video depth model runs over a clip: Video Depth Anything's two
/// drivers ([`bunsen::kits::images::depth::driver::video`]).
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoDepthMode {
    /// Windows of the model's frames, stitched: each frame's map once it is
    /// final, 8 frames behind.
    Windowed,

    /// A frame at a time over cached earlier frames: each frame's map as
    /// soon as it is in.
    Streaming,
}

impl VideoDepthMode {
    /// The depth maps of `source`'s frames through `model`, of the model's
    /// `card`, on `device`: windowed, its windows' per-frame parts
    /// `frame_chunk` frames at once; or streaming.
    ///
    /// # Errors
    /// Up front, the driver's: `try_estimate_video_depth_frames`'s or
    /// `try_stream_video_depth_frames`'s; then a frame's, as an item.
    pub fn try_estimate<'a, S: ImageFrameSource + 'a>(
        self,
        model: &'a dyn ImageDensePredictor,
        card: &ImageModelCard,
        source: S,
        device: &Device,
        frame_chunk: usize,
    ) -> BunsenResult<VideoDepthMaps<'a>> {
        Ok(match self {
            Self::Windowed => Box::new(try_estimate_video_depth_frames(
                model,
                card,
                source,
                device,
                &VideoDepthConfig::new().with_frame_chunk(frame_chunk),
            )?),
            Self::Streaming => Box::new(try_stream_video_depth_frames(
                model,
                card,
                source,
                device,
                &VideoDepthStreamConfig::new(),
            )?),
        })
    }
}

impl VideoDepthMode {
    /// The blocks a live run samples for this mode's driver over a model's
    /// `window` frames: windowed, the window, then its step (32, then 22),
    /// shifted by the blend (8), by the schedule
    /// [`try_estimate`](Self::try_estimate) runs; streaming, a frame each.
    ///
    /// # Errors
    /// [`LiveBlockShape::try_windowed`]'s, windowed.
    pub fn try_live_block_shape(
        self,
        window: usize,
    ) -> BunsenResult<LiveBlockShape> {
        match self {
            Self::Windowed => LiveBlockShape::try_windowed(window, &VideoDepthConfig::new()),
            Self::Streaming => Ok(LiveBlockShape::streaming()),
        }
    }

    /// The `--frame-chunk` of a windowed run, `frame_chunk` or its default
    /// ([`VIDEO_DEPTH_ANYTHING_FRAME_CHUNK`]).
    ///
    /// # Errors
    /// A user [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)
    /// error for a `--frame-chunk` with `--mode streaming`, which has no use
    /// for it.
    pub fn try_frame_chunk(
        self,
        frame_chunk: Option<usize>,
    ) -> BunsenResult<usize> {
        match (self, frame_chunk) {
            (Self::Streaming, Some(_)) => Err(BunsenError::constraint(
                "--frame-chunk is a windowed run's: --mode streaming runs a frame at a time",
            )
            .with_blame(BunsenBlame::User)),
            (_, chunk) => Ok(chunk.unwrap_or(VIDEO_DEPTH_ANYTHING_FRAME_CHUNK)),
        }
    }
}

/// The frames of `model`'s clip, from its
/// [`dense_frames`](ImageDensePredictor::dense_frames) `frames`: a video
/// depth model's window.
///
/// # Errors
/// [`Unsupported`](bunsen::errors::BunsenErrorCategory::Unsupported)/[`User`](bunsen::errors::BunsenBlame::User)
/// for a model of single images (no `frames`), with the help to run it with
/// `images depth run`.
pub fn try_video_window(
    model: &str,
    frames: Option<usize>,
) -> BunsenResult<usize> {
    frames.ok_or_else(|| {
        BunsenError::unsupported(format!(
            "{model} estimates single images' depth, not a video's"
        ))
        .with_blame(BunsenBlame::User)
        .with_help("`images depth run` runs it on image files, one at a time")
        .with_help("`video depth run --model list` lists the depth models")
    })
}

#[cfg(test)]
mod tests {
    use bunsen::errors::testing::ErrorMatcher;
    use clap::ValueEnum;

    use super::*;

    /// A video model's window is its frames; a model of single images is
    /// refused, with the help to run it with `images depth run`.
    #[test]
    fn test_try_video_window() {
        assert_eq!(try_video_window("vda", Some(32)).unwrap(), 32);
        ErrorMatcher::unsupported()
            .blame(BunsenBlame::User)
            .message_contains("ultralytics/yolo26n-depth estimates single images' depth")
            .report_contains("`images depth run`")
            .assert_err(&try_video_window("ultralytics/yolo26n-depth", None));
    }

    /// A frame chunk is windowed mode's, 4 by default; streaming refuses
    /// one.
    #[test]
    fn test_frame_chunk_is_windowed_only() {
        let windowed = VideoDepthMode::Windowed;
        assert_eq!(
            windowed.try_frame_chunk(None).unwrap(),
            VIDEO_DEPTH_ANYTHING_FRAME_CHUNK
        );
        assert_eq!(windowed.try_frame_chunk(Some(8)).unwrap(), 8);
        assert_eq!(
            VideoDepthMode::Streaming.try_frame_chunk(None).unwrap(),
            VIDEO_DEPTH_ANYTHING_FRAME_CHUNK
        );
        ErrorMatcher::constraint()
            .blame(BunsenBlame::User)
            .message_contains("--mode streaming")
            .assert_err(&VideoDepthMode::Streaming.try_frame_chunk(Some(8)));
    }

    /// The live blocks: windowed 32 then 22, shifted 8; streaming 1.
    #[test]
    fn test_live_block_shape() {
        assert_eq!(
            VideoDepthMode::Windowed.try_live_block_shape(32).unwrap(),
            LiveBlockShape {
                first_frames: 32,
                frames: 22,
                shift: 8,
            }
        );
        assert_eq!(
            VideoDepthMode::Streaming.try_live_block_shape(32).unwrap(),
            LiveBlockShape::streaming()
        );
        ErrorMatcher::constraint().assert_err(&VideoDepthMode::Windowed.try_live_block_shape(4));
    }

    /// The modes' names, as `--mode` takes them and the summary prints them.
    #[test]
    fn test_mode_names() {
        let names: Vec<String> = VideoDepthMode::value_variants()
            .iter()
            .map(|m| m.to_possible_value().unwrap().get_name().to_string())
            .collect();
        assert_eq!(names, ["windowed", "streaming"]);
        assert_eq!(
            serde_json::to_string(&VideoDepthMode::Streaming).unwrap(),
            "\"streaming\""
        );
    }
}
