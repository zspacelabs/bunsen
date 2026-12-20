//! A clip's inputs through a video depth model, to a depth map per frame.

use alloc::{
    boxed::Box,
    vec::Vec,
};

use burn::Tensor;

use super::{
    VideoDepthConfig,
    VideoDepthStitcher,
    windows::{
        VideoDepthRun,
        VideoDepthWindow,
        VideoDepthWindows,
    },
};
use crate::{
    errors::{
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
    },
    kits::images::{
        depth::driver::DepthMap,
        support::{
            card::ImageModelCard,
            dense::ImageDensePredictor,
            transform::ImageGeometry,
        },
    },
    ops::images::source_maps::try_maps_to_source,
};

/// A clip's depth maps, one per frame, in order, each yielded once it is
/// final: the iterator
/// [`try_estimate_video_depth`] and `try_estimate_video_depth_frames`
/// return.
///
/// Each item is a frame's [`DepthMap`], at its source's size, of the card's
/// [`DepthKind`](crate::kits::images::support::card::DepthKind). The
/// iterator reads the clip a window at a time, as its items are taken: the
/// first window's frames, then each next window's new frames once the frames
/// before them are yielded. A frame is final once the next window has
/// blended it, so a window's last
/// [`blend`](VideoDepthConfig::blend) frames wait for the next window.
///
/// After an error (an input's, the model's, the stitching), it ends.
pub struct VideoDepthEstimates<'a, I> {
    run: VideoDepthRun<'a, I, f32>,
}

impl<I> VideoDepthEstimates<'_, I>
where
    I: Iterator<Item = BunsenResult<(Tensor<3>, ImageGeometry)>>,
{
    /// The clip's frames read so far (the fill past its end aside): the
    /// frames of the windows run, and of the one running.
    pub fn frames_read(&self) -> usize {
        self.run.frames_read()
    }
}

impl<I> Iterator for VideoDepthEstimates<'_, I>
where
    I: Iterator<Item = BunsenResult<(Tensor<3>, ImageGeometry)>>,
{
    type Item = BunsenResult<DepthMap>;

    fn next(&mut self) -> Option<Self::Item> {
        self.run.next()
    }
}

/// The depth maps of a clip's model inputs, through a video depth model's
/// windows, stitched: Video Depth Anything's windowed inference
/// (`infer_video_depth`).
///
/// See the [errors convention](crate::errors#convention-try_x-and-x).
///
/// # Arguments
///
/// - `model`: the video depth model: one of clips of frames
///   ([`dense_frames`](ImageDensePredictor::dense_frames)), a window each.
/// - `card`: its card; its [`try_depth`](ImageModelCard::try_depth) task names
///   the depth set, its kind (a relative kind's windows are aligned, a
///   [`Metric`](crate::kits::images::support::card::DepthKind::Metric) one's
///   are not) and its resize to the source.
/// - `inputs`: the clip's frames, in order, one at a time: each its `[channels,
///   height, width]` model input and its [`ImageGeometry`], every frame's the
///   same (a frame source's through its `eval_inputs`, or a tensor's frames
///   with their geometries).
/// - `config`: the windows' schedule and the frames per chunk of a window's
///   forward.
///
/// # Returns
///
/// The frames' depth maps, as they become final ([`VideoDepthEstimates`]).
///
/// # Errors
///
/// Up front:
/// - [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
///   card with no depth task, or a model of single images;
/// - [`VideoDepthConfig::try_validate`]'s for the model's window.
///
/// Then, as an item (the last):
/// - an input's error;
/// - [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a frame
///   of another geometry or input size than the clip's first, an input not of
///   its geometry's size, or a geometry [`try_maps_to_source`] refuses;
/// - [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
///   geometry of a cropped image (a depth map covers the whole source);
/// - [`ImageDepthCard::try_take_depth_map`](crate::kits::images::support::card::ImageDepthCard::try_take_depth_map)'s.
///
/// # Example
///
/// A tensor's frames, `[frames, channels, height, width]`, all of one
/// geometry:
///
/// ```rust,ignore
/// let inputs = images.iter_dim(0).map(|x| Ok((x.squeeze_dim(0), geometry)));
/// let maps = try_estimate_video_depth(&model, &card, inputs, &VideoDepthConfig::new())?
///     .collect::<BunsenResult<Vec<_>>>()?;
/// ```
pub fn try_estimate_video_depth<'a, I>(
    model: &'a dyn ImageDensePredictor,
    card: &ImageModelCard,
    inputs: I,
    config: &VideoDepthConfig,
) -> BunsenResult<VideoDepthEstimates<'a, I::IntoIter>>
where
    I: IntoIterator<Item = BunsenResult<(Tensor<3>, ImageGeometry)>>,
{
    let depth = card.try_depth()?.clone();
    let frames = model.dense_frames().ok_or_else(|| {
        BunsenError::unsupported(
            "a video depth model, of clips of frames; this one takes single images \
             (`try_estimate_depth`)",
        )
    })?;
    let stitcher = VideoDepthStitcher::try_new(config, frames, depth.kind)?;
    let windows = VideoDepthWindows::new(inputs.into_iter(), frames, config);
    let chunk = config.frame_chunk;
    let run = move |window: VideoDepthWindow| -> BunsenResult<Vec<DepthMap>> {
        let VideoDepthWindow { images, geometry } = window;
        let [_, _, height, width] = images.dims();
        let frame = geometry.frame([height, width], geometry.try_uncropped_offset("depth map")?);
        let map = depth.try_take_depth_map(model.forward_dense_chunked(images, chunk))?;
        // The window's maps as one image's channels: they share its frame.
        let [count, _, h, w] = map.dims();
        let values = try_maps_to_source(map.reshape([count, h, w]), &frame, depth.resize)?
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .or_category(BunsenErrorCategory::Invariant, "reading a depth map")?;
        let [sh, sw] = frame.size;
        values
            .chunks_exact(sh * sw)
            .map(|v| DepthMap::try_new(frame.size, v.to_vec()))
            .collect()
    };
    Ok(VideoDepthEstimates {
        run: VideoDepthRun::new(windows, Box::new(run), stitcher),
    })
}
