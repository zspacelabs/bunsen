//! The `images classify` command group.

use bunsen::errors::BunsenResult;

use super::images_classify_run::ImagesClassifyRunCommand;
use crate::{
    images::ImagesClassifyTask,
    support::{
        ModelFetchCommand,
        ModelListCommand,
    },
};

/// `bunsen-tool images classify`'s commands: image files to their top classes
/// with a pretrained image classifier (`images classify run`); `images classify
/// list` and `images classify fetch` are its checkpoints'.
#[derive(clap::Args, Debug)]
pub struct ImagesClassifyCommandGroup {
    #[clap(subcommand)]
    command: ImagesClassifySubCommand,
}

#[derive(clap::Subcommand, Debug)]
pub enum ImagesClassifySubCommand {
    /// Classifies image files: each one's top classes, most probable first.
    ///
    /// Each image goes through the checkpoint's own eval transform (timm's
    /// `pretrained_cfg`: its size, filter, crop and normalization).
    Run(Box<ImagesClassifyRunCommand>),

    /// The checkpoints bunsen knows by name.
    ///
    /// Each one's origin, and each of its files' path and whether it is
    /// cached.
    List(ModelListCommand<ImagesClassifyTask>),

    /// Brings every file of the named checkpoints into the weights cache.
    Fetch(ModelFetchCommand<ImagesClassifyTask>),
}

impl ImagesClassifyCommandGroup {
    /// Runs the command.
    pub fn run(&self) -> BunsenResult<()> {
        match &self.command {
            ImagesClassifySubCommand::Run(cmd) => cmd.run(),
            ImagesClassifySubCommand::List(cmd) => cmd.run(),
            ImagesClassifySubCommand::Fetch(cmd) => cmd.run(),
        }
    }
}
