//! # Video depth: a clip's depth, window by window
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
//! [ref:chen2025vda]: https://arxiv.org/abs/2501.12375

mod config;
mod estimate;
#[cfg(feature = "images")]
mod estimate_frames;
mod stitcher;
mod windows;

pub use config::*;
pub use estimate::*;
#[cfg(feature = "images")]
pub use estimate_frames::*;
pub use stitcher::*;

#[cfg(all(test, feature = "store"))]
mod stitch_fixture_tests;
#[cfg(all(test, feature = "images"))]
mod video_toy_tests;
