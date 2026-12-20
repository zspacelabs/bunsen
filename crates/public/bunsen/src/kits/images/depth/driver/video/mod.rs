//! # Video depth: a clip's depth, window by window or a frame at a time
//!
//! Video Depth Anything's windowed inference
//! ([Chen et al. 2025][ref:chen2025vda]; `infer_video_depth`), for a model
//! that mixes a clip's frames: a window of the model's frames
//! ([`dense_frames`](crate::kits::images::support::dense::ImageDensePredictor::dense_frames),
//! 32) at a time, stitched into one depth map per frame.
//!
//! - **Windows:** the first window is the clip's first frames; each later one
//!   re-feeds the last window's *inputs* at its
//!   [`keyframes`](VideoDepthConfig::keyframes) as its first frames (the source
//!   is never sought), then the next new frames, stepping `frames - overlap`
//!   (22) frames on. The last window is filled with the clip's last frame
//!   repeated.
//! - **Per window:** the model's map of each frame back to the source's size by
//!   the card's resize; then, for a relative
//!   [`DepthKind`](crate::kits::images::support::card::DepthKind), the window
//!   scaled and shifted onto the last by least squares on the re-fed keyframes
//!   (a metric model's windows keep their scale); the overlap's last
//!   [`blend`](VideoDepthConfig::blend) (8) frames blended linearly from the
//!   last window into this one; the depth clamped at 0
//!   ([`VideoDepthStitcher`]).
//! - **Output:** each frame's [`DepthMap`](super::DepthMap) once, in order,
//!   when it is final: a window's last `blend` frames wait for the next window.
//!   The fill's maps are dropped.
//!
//! The driver holds one window of model inputs, the re-fed keyframes'
//! between windows, and the depth maps of the frames waiting on a blend:
//! never the clip.
//!
//! - [`try_estimate_video_depth`]: a clip's model inputs, one frame at a time,
//!   each with its geometry, to [`VideoDepthEstimates`], an iterator of the
//!   frames' depth maps.
//! - `try_estimate_video_depth_frames` (feature `images`): a frame source
//!   (`kits::images::support::frames`) through the card's eval transform, to
//!   the same.
//! - [`VideoDepthConfig`]: the windows' schedule (upstream's by default) and
//!   the frames per chunk of a window's forward, a run-time setting.
//! - [`VideoDepthStitcher`]: the stitching alone, on windows of depth maps.
//!
//! ## Streaming
//!
//! Video Depth Anything's streaming mode (`video_depth_stream.py`,
//! `infer_video_depth_one`): a frame at a time, its depth map as soon as it
//! is in, for live input. The model runs on the frame alone, its frame
//! attentions over the cached inputs of earlier frames
//! ([`DenseFrameCache`](crate::blocks::images::models::dense_prediction::DenseFrameCache)):
//! the first frame, a far frame [`gap`](VideoDepthStreamConfig::gap) (41)
//! back, and the last `frames - 3` (29); each map goes back to the source's
//! size, with no alignment and no blend. Its cache holds at most `gap + 1`
//! frames' caches.
//!
//! - [`try_stream_video_depth`]: a clip's model inputs, one frame at a time, to
//!   [`VideoDepthStreamEstimates`], an iterator of the frames' depth maps.
//! - `try_stream_video_depth_frames` (feature `images`): a frame source through
//!   the card's eval transform, to the same.
//! - [`VideoDepthStreamer`]: the stream a frame at a time, pushed by its
//!   caller.
//! - [`VideoDepthStreamConfig`]: the cache's schedule (upstream's by default).
//!
//! ## Architecture
#![doc = architecture_doc!("depth_outputs/summary")]
//!
//! See [Depth Outputs][mp:depth_outputs] for the rest: relative inverse and
//! metric depth, least-squares scale and shift, the heads' tails, the resize
//! back to the source, and how a clip's windows are aligned and blended.
//!
//! [mp:depth_outputs]: https://zspacelabs.ai/bunsen/book/modelopedia/d-depth.html
//! [ref:chen2025vda]: https://arxiv.org/abs/2501.12375

mod config;
mod estimate;
#[cfg(feature = "images")]
mod estimate_frames;
mod stitcher;
mod stream;
#[cfg(feature = "images")]
mod stream_frames;
mod windows;

pub use config::*;
pub use estimate::*;
#[cfg(feature = "images")]
pub use estimate_frames::*;
pub use stitcher::*;
pub use stream::*;
#[cfg(feature = "images")]
pub use stream_frames::*;

#[cfg(all(test, feature = "store"))]
mod stitch_fixture_tests;
#[cfg(all(test, feature = "store"))]
mod stream_toy_tests;
#[cfg(all(test, feature = "images"))]
mod video_toy_tests;
