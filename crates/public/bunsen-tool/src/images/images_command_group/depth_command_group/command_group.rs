//! The `images depth` command group.

use bunsen::errors::BunsenResult;

use super::images_depth_run::ImagesDepthRunCommand;
use crate::{
    images::ImagesDepthTask,
    support::{
        ModelFetchCommand,
        ModelListCommand,
    },
};

/// `bunsen-tool images depth`'s commands: image files to a depth per pixel
/// with a pretrained depth estimator (`images depth run`); `images depth
/// list` and `images depth fetch` are its checkpoints'.
#[derive(clap::Args, Debug)]
pub struct ImagesDepthCommandGroup {
    #[clap(subcommand)]
    command: ImagesDepthSubCommand,
}

#[derive(clap::Subcommand, Debug)]
pub enum ImagesDepthSubCommand {
    /// Estimates each pixel's depth in image files.
    ///
    /// The depth is the model's kind: in metres, or a relative inverse depth
    /// (near large); the summary prints which.
    ///
    /// Each image goes through the checkpoint's own eval transform (a YOLO
    /// depth estimator's stretch), and its depth map comes back at the
    /// image's own size.
    Run(Box<ImagesDepthRunCommand>),

    /// The checkpoints bunsen knows by name.
    ///
    /// Each one's origin, and each of its files' path and whether it is
    /// cached.
    List(ModelListCommand<ImagesDepthTask>),

    /// Brings every file of the named checkpoints into the weights cache.
    Fetch(ModelFetchCommand<ImagesDepthTask>),
}

impl ImagesDepthCommandGroup {
    /// Runs the command.
    pub fn run(&self) -> BunsenResult<()> {
        match &self.command {
            ImagesDepthSubCommand::Run(cmd) => cmd.run(),
            ImagesDepthSubCommand::List(cmd) => cmd.run(),
            ImagesDepthSubCommand::Fetch(cmd) => cmd.run(),
        }
    }
}
