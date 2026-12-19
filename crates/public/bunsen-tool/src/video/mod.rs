//! Video on bunsen's image kits, as `bunsen-tool video` runs them: a task per
//! command group, over a video's frames.
//!
//! - [`VideoCommandGroup`], the commands `video <depth>`.
//!   - `video depth run`: a video's frames to a depth map per frame
//!     ([`VideoDepthCommandGroup`]).
//! - [`VideoDepthTask`]: `video depth`'s
//!   [`ModelTask`](crate::support::ModelTask), over the depth kits, a video
//!   depth model by default; [`VideoDepthMode`]: the driver it runs, windowed
//!   or streaming.
//! - [`try_frame_input`] and [`FrameOutputDir`]: a run's frames from its inputs
//!   (a directory, image files, or with the `ffmpeg` feature a video file), and
//!   the files it writes per frame.

mod frames;
mod video_command_group;
mod video_depth_mode;
mod video_depth_task;

pub use frames::*;
pub use video_command_group::*;
pub use video_depth_mode::*;
pub use video_depth_task::*;
