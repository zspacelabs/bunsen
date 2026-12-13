//! The `images detect` command group.

use bunsen::errors::BunsenResult;

use super::images_detect_run::ImagesDetectRunCommand;
use crate::{
    images::ImagesDetectTask,
    support::{
        ModelFetchCommand,
        ModelListCommand,
    },
};

/// `bunsen-tool images detect`'s commands: image files to the objects in them
/// with a pretrained detector (`images detect run`); `images detect list` and
/// `images detect fetch` are its checkpoints'.
#[derive(clap::Args, Debug)]
pub struct ImagesDetectCommandGroup {
    #[clap(subcommand)]
    command: ImagesDetectSubCommand,
}

#[derive(clap::Subcommand, Debug)]
pub enum ImagesDetectSubCommand {
    /// Detects objects in image files: each one's boxes, best first.
    ///
    /// Each image goes through the checkpoint's own eval transform (a
    /// YOLO detector's letterbox), and each box comes back in the image's
    /// own pixels.
    Run(Box<ImagesDetectRunCommand>),

    /// The checkpoints bunsen knows by name.
    ///
    /// Each one's origin, and each of its files' path and whether it is
    /// cached.
    List(ModelListCommand<ImagesDetectTask>),

    /// Brings every file of the named checkpoints into the weights cache.
    Fetch(ModelFetchCommand<ImagesDetectTask>),
}

impl ImagesDetectCommandGroup {
    /// Runs the command.
    pub fn run(&self) -> BunsenResult<()> {
        match &self.command {
            ImagesDetectSubCommand::Run(cmd) => cmd.run(),
            ImagesDetectSubCommand::List(cmd) => cmd.run(),
            ImagesDetectSubCommand::Fetch(cmd) => cmd.run(),
        }
    }
}
