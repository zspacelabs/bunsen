//! # Video Depth Anything validation
//!
//! bunsen's `depth_anything` kit's temporal rows against upstream
//! Video-Depth-Anything (`DepthAnything/Video-Depth-Anything` at `4f5ae23`):
//! the relative rows (`depth-anything/video-depth-anything-small` …) and the
//! metric ones (`depth-anything/metric-video-depth-anything-small` …),
//! parameterised by catalog row. Their fixtures come from
//! `validation/tools/gen_vda_fixtures.py`.
//!
//! The video is the workspace's committed CC0 clip ([`CLIP`]: 50 frames of
//! 640x360), its frames extracted once to PNG files by `ffmpeg` into the
//! local cache ([`frames_dir`](validation_support::photos::PhotoFixtureLayout::frames_dir)),
//! which the reference and bunsen both read. What is committed is what the
//! reference computes from them, per row, in
//! `testdata/dense_prediction/depth_anything/<segment>.safetensors`
//! ([`VideoFixture`]) and, for its streaming mode, in
//! `testdata/dense_prediction/depth_anything/stream/<segment>.safetensors`
//! ([`StreamFixture`]); the reference's preprocessed window is pixels, and
//! stays in the local cache ([`FIXTURES`]). The fixture pins each frame's
//! pixels, and the window input's.
//!
//! ## Making the fixtures
//!
//! As the Depth Anything V2 rows' (the family's docs), with this generator:
//! `depth-fixture-plan` writes the plan, each of these rows with the clip and
//! its frames' directory; then `python -I validation/tools/gen_vda_fixtures.py
//! plan.json --upstream UPSTREAM` in its venv extracts the frames (once),
//! runs the reference, writes the window input into the cache and each row's
//! fixtures (`--checks clip stream` picks them, both by default).
//!
//! ## The checks
//!
//! Per row, three tests:
//!
//! - **The model** (`models::depth_anything::window::<segment>`): the
//!   reference's first window of [`WINDOW`] preprocessed frames (its digest the
//!   fixture's) through the model, its backbone and heads a few frames at a
//!   time as the video driver runs it; each frame's map, at the input's size,
//!   its statistics and an 8x8 grid of block means ([`block_means`]). bunsen's
//!   own preprocessing of the same frames, through the frame directory source
//!   and the card's transform, is held to the reference's window at a
//!   tolerance.
//! - **The video** (`models::depth_anything::clip::<segment>`): the clip's 50
//!   frames, read from their directory through
//!   `try_estimate_video_depth_frames` (bunsen's preprocessing, the model's
//!   three windows, the keyframes re-fed, the stitching), against upstream's
//!   `infer_video_depth(fp32=True)`: each frame's depth map at the clip's size,
//!   its statistics and a `32x32` grid of its pixels.
//! - **The stream** (`models::depth_anything::stream::<segment>`): the clip's
//!   50 frames, read from their directory through
//!   `try_stream_video_depth_frames` (bunsen's preprocessing, the model a frame
//!   at a time, its frame attentions over the cached earlier frames by
//!   upstream's schedule, past its gap of [`STREAM_GAP`]), against upstream's
//!   streaming mode, `infer_video_depth_one(fp32=True)` frame by frame: each
//!   frame's depth map at the clip's size, its statistics and a `32x32` grid of
//!   its pixels.
//!
//! Each value is compared over the reference's greatest value in its check,
//! as the Depth Anything V2 rows compare theirs. The metric rows have their
//! own bounds (`checks::METRIC_F32`): their peak is the far scene's, and
//! their windows are not aligned. The checks run in f32: the
//! rows' checkpoints store f32, and a load never narrows them; the
//! reference runs upstream's fp32 path.

/// The rows, fixtures and block means, shared by the checks.
#[macro_use]
mod support;

pub use support::*;

#[cfg(feature = "checkpoints")]
pub mod checks;
