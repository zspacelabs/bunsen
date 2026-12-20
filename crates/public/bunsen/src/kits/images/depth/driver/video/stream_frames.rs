//! A frame source through a video depth model a frame at a time.

use burn::prelude::Device;

use super::{
    VideoDepthStreamConfig,
    VideoDepthStreamEstimates,
    try_stream_video_depth,
};
use crate::{
    errors::BunsenResult,
    kits::images::support::{
        card::ImageModelCard,
        dense::ImageDensePredictor,
        frames::{
            ImageEvalFrames,
            ImageFrameSource,
        },
    },
};

/// The depth maps of a frame source's frames, each through `card`'s eval
/// transform to its model input on `device`, then through
/// [`try_stream_video_depth`]: a map per frame as soon as it is read.
///
/// The source is read a frame at a time, as the maps are taken; never
/// sought, never held whole.
///
/// See the [errors convention](crate::errors#convention-try_x-and-x).
///
/// # Returns
///
/// The frames' depth maps, one per frame ([`VideoDepthStreamEstimates`]).
///
/// # Errors
///
/// [`try_stream_video_depth`]'s; a frame's read or transform error is an
/// item ([`ImageEvalFrames`]'s, framed with its index).
pub fn try_stream_video_depth_frames<'a, S: ImageFrameSource>(
    model: &'a dyn ImageDensePredictor,
    card: &ImageModelCard,
    source: S,
    device: &Device,
    config: &VideoDepthStreamConfig,
) -> BunsenResult<VideoDepthStreamEstimates<'a, ImageEvalFrames<S>>> {
    try_stream_video_depth(
        model,
        card,
        source.eval_inputs(&card.transform, device),
        config,
    )
}
