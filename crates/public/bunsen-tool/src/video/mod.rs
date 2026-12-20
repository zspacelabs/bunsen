//! Video on bunsen's image kits, as `bunsen-tool video` runs them: a task per
//! command group, over a video's frames.
//!
//! - [`VideoCommandGroup`], the commands `video <depth>`.
//!   - `video depth run`: a video's frames to a depth map per frame
//!     ([`VideoDepthCommandGroup`]).
//!   - `video depth live`: a camera's depth, shown as it captures (features
//!     `ffmpeg` and `preview`).
//! - [`VideoDepthTask`]: `video depth`'s
//!   [`ModelTask`](crate::support::ModelTask), over the depth kits, a video
//!   depth model by default; [`VideoDepthMode`]: the driver it runs, windowed
//!   or streaming.
//! - [`try_frame_input`] and [`FrameOutputDir`]: a run's frames from its inputs
//!   (a directory, image files, or with the `ffmpeg` feature a video file), and
//!   the files it writes per frame.
//! - A live run's parts: [`LiveFrameReader`], a thread that keeps a live
//!   source's newest frame in a [`NewestFrameSlot`]; [`LiveFrames`], the frame
//!   source a driver reads it through; [`LiveDepthView`], the picture of each
//!   frame's depth; [`LiveDepthRun`], the loop, to a [`LiveDepthSink`]; and
//!   with the `preview` feature `LiveDepthWindow`, the window it shows in.

mod frames;
mod live_depth;
mod live_frames;
mod live_view;
#[cfg(feature = "preview")]
mod live_window;
mod video_command_group;
mod video_depth_mode;
mod video_depth_task;

pub use frames::*;
pub use live_depth::*;
pub use live_frames::*;
pub use live_view::*;
#[cfg(feature = "preview")]
pub use live_window::*;
pub use video_command_group::*;
pub use video_depth_mode::*;
pub use video_depth_task::*;
