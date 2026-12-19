//! The `video depth` command group.

use bunsen::errors::BunsenResult;

use super::video_depth_run::VideoDepthRunCommand;

/// `bunsen-tool video depth`'s commands: a video's frames to a depth map per
/// frame with a video depth model (`video depth run`). Its checkpoints are
/// `images depth list`'s and `images depth fetch`'s.
#[derive(clap::Args, Debug)]
pub struct VideoDepthCommandGroup {
    #[clap(subcommand)]
    command: VideoDepthSubCommand,
}

#[derive(clap::Subcommand, Debug)]
pub enum VideoDepthSubCommand {
    /// Estimates each pixel's depth in a video's frames.
    ///
    /// The frames are a directory of image files, read in name order, or
    /// image files in order. The model runs over them windowed (by default)
    /// or streaming (`--mode`), and each frame's depth map comes back at the
    /// frame's own size. The depth is the model's kind: in metres, or a
    /// relative inverse depth (near large); the summary prints which.
    Run(Box<VideoDepthRunCommand>),
}

impl VideoDepthCommandGroup {
    /// Runs the command.
    pub fn run(&self) -> BunsenResult<()> {
        match &self.command {
            VideoDepthSubCommand::Run(cmd) => cmd.run(),
        }
    }
}
