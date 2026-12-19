//! # A video's frames, one at a time
//!
//! What a video model's driver reads: a video's frames, decoded, in order, one
//! at a time, each to a model input through the image eval transform (feature
//! `images`).
//!
//! - [`ImageFrameSource`]: the seam. An iterator of decoded frames
//!   (`BunsenResult<RgbImage>`), and the count of frames left when the source
//!   knows it ([`frames_left`](ImageFrameSource::frames_left)).
//! - [`ImageFileFrames`]: image files, from a list
//!   ([`try_from_paths`](ImageFileFrames::try_from_paths)) or a directory's
//!   image files in name order
//!   ([`try_from_dir`](ImageFileFrames::try_from_dir)).
//! - [`ImageTensorFrames`]: an in-memory `[frames, 3, height, width]` tensor of
//!   `[0, 1]` pixels.
//! - [`ImageEvalFrames`]: a source's frames through an eval transform
//!   ([`eval_inputs`](ImageFrameSource::eval_inputs)); for each frame, a
//!   `[channels, height, width]` model input and its
//!   [`ImageGeometry`](crate::kits::images::support::transform::ImageGeometry),
//!   exactly as
//!   [`try_eval_input_with_geometry`](crate::kits::images::support::eval::try_eval_input_with_geometry)
//!   makes one image's.
//!
//! ## Memory
//!
//! A source holds one decoded frame at a time, never the clip: a video driver
//! holds one window of model inputs, and a long clip's frames together do not
//! fit in memory. A file source decodes each file when it is read; the tensor
//! source holds the tensor it was given, and reads one frame of it to the host
//! at a time.
//!
//! ## Evolution contract
//!
//! Every frame source implements [`ImageFrameSource`], and every consumer (a
//! video driver, a tool) takes one, so a new source plugs in without a change
//! to them: a video file decoded by `ffmpeg`, a live camera. A source:
//!
//! - yields frames in presentation order, each decoded to 8-bit RGB;
//! - yields an error in a frame's place, never skipping it; a consumer decides
//!   whether to go on;
//! - knows its remaining count or says it does not (a camera never ends);
//! - never seeks: a consumer that needs an earlier frame keeps it.
//!
//! A source picked at run time is a `Box<dyn ImageFrameSource>`, which is one
//! too. What a later source knows beyond its frames (a frame rate, a frame's
//! name) is a provided method on the trait, so the sources already written
//! keep compiling.

mod file_frames;
mod frame_source;
mod tensor_frames;

pub use file_frames::*;
pub use frame_source::*;
pub use tensor_frames::*;
