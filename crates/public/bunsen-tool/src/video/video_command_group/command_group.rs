//! The `video` command group.

use bunsen::errors::BunsenResult;

use super::*;

/// `bunsen-tool video`'s commands, a group per task over a video's frames:
/// `video depth run` (a depth map per frame) and `video depth live` (a
/// camera's depth, shown as it captures).
#[derive(clap::Args, Debug)]
pub struct VideoCommandGroup {
    #[clap(subcommand)]
    command: VideoSubCommand,
}

#[derive(clap::Subcommand, Debug)]
pub enum VideoSubCommand {
    /// Depth estimation over a video's frames with Video Depth Anything.
    ///
    /// A video's frames to a depth map per frame, consistent from frame to
    /// frame (`video depth run`); a camera's depth, shown as it captures
    /// (`video depth live`).
    Depth(VideoDepthCommandGroup),
}

impl VideoCommandGroup {
    /// Runs the command.
    pub fn run(&self) -> BunsenResult<()> {
        match &self.command {
            VideoSubCommand::Depth(cmd) => cmd.run(),
        }
    }
}
