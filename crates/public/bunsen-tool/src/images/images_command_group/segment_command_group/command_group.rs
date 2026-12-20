//! The `images segment` command group.

use bunsen::errors::BunsenResult;

use super::images_segment_run::ImagesSegmentRunCommand;
use crate::{
    images::ImagesSegmentTask,
    support::{
        ModelFetchCommand,
        ModelListCommand,
    },
};

/// `bunsen-tool images segment`'s commands: image files to a class per pixel
/// with a pretrained semantic segmenter (`images segment run`); `images
/// segment list` and `images segment fetch` are its checkpoints'.
#[derive(clap::Args, Debug)]
pub struct ImagesSegmentCommandGroup {
    #[clap(subcommand)]
    command: ImagesSegmentSubCommand,
}

#[derive(clap::Subcommand, Debug)]
pub enum ImagesSegmentSubCommand {
    /// Labels every pixel of image files with a class.
    ///
    /// Each image goes through the checkpoint's own eval transform (a YOLO
    /// segmenter's letterbox), and its class map comes back at the image's
    /// own size.
    Run(Box<ImagesSegmentRunCommand>),

    /// The checkpoints bunsen knows by name.
    ///
    /// Each one's origin, and each of its files' path and whether it is
    /// cached.
    List(ModelListCommand<ImagesSegmentTask>),

    /// Brings every file of the named checkpoints into the weights cache.
    Fetch(ModelFetchCommand<ImagesSegmentTask>),
}

impl ImagesSegmentCommandGroup {
    /// Runs the command.
    pub fn run(&self) -> BunsenResult<()> {
        match &self.command {
            ImagesSegmentSubCommand::Run(cmd) => cmd.run(),
            ImagesSegmentSubCommand::List(cmd) => cmd.run(),
            ImagesSegmentSubCommand::Fetch(cmd) => cmd.run(),
        }
    }
}
