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
//!   source's newest frame in a [`NewestFrameSlot`]; [`LiveDepthView`], the
//!   picture of each frame's depth; [`LiveDepthRun`], the run's sampler,
//!   processor and display, to a [`LiveDepthSink`], and its
//!   [`LiveDepthReport`]; and with the `preview` feature `LiveDepthWindow`, the
//!   window it shows in.
//! - A live run's pacing, each part apart from its thread, its time read from a
//!   [`LiveClock`] or passed in:
//!   - [`LiveWindowTimeEstimate`]: the window processing time D, from the times
//!     measured;
//!   - [`LivePacedSampler`]: when to take the newest camera frame (every D/W,
//!     at most `--fps`), into blocks of W frames ([`LiveBlockShape`]), each
//!     frame stamped with its offset in its block ([`LiveFrameStamp`]), a full
//!     block held for the processor; and its thread's loop
//!     ([`LivePacedSampler::run`]);
//!   - [`LiveBlockFrames`]: the blocks as the driver's frame source, through a
//!     [`LiveBlockHandoff`], timing the processor's run over each block and
//!     keeping each frame's stamp for its map ([`LiveHandedFrames`]);
//!   - [`LivePresentationClock`]: when to show each map, its capture time plus
//!     one delay L.
//! - [`testing`]: a [`LiveClock`] that moves only when told.

mod frames;
mod live_block_frames;
mod live_clock;
mod live_depth;
mod live_depth_report;
mod live_frames;
mod live_presentation;
mod live_sampler;
mod live_view;
#[cfg(feature = "preview")]
mod live_window;
mod live_window_time;
pub mod testing;
mod video_command_group;
mod video_depth_mode;
mod video_depth_task;

#[cfg(test)]
mod live_depth_tests;
#[cfg(test)]
mod live_pacing_tests;

pub use frames::*;
pub use live_block_frames::*;
pub use live_clock::*;
pub use live_depth::*;
pub use live_depth_report::*;
pub use live_frames::*;
pub use live_presentation::*;
pub use live_sampler::*;
pub use live_view::*;
#[cfg(feature = "preview")]
pub use live_window::*;
pub use live_window_time::*;
pub use video_command_group::*;
pub use video_depth_mode::*;
pub use video_depth_task::*;
