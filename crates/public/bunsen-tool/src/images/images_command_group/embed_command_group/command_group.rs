//! The `images embed` command group.

use bunsen::errors::BunsenResult;

use super::images_embed_run::ImagesEmbedRunCommand;
use crate::{
    images::ImagesEmbedTask,
    support::{
        ModelFetchCommand,
        ModelListCommand,
    },
};

/// `bunsen-tool images embed`'s commands: image files to their pooled features
/// with a pretrained image model (`images embed run`); `images embed list`
/// and `images embed fetch` are its checkpoints', classify's.
#[derive(clap::Args, Debug)]
pub struct ImagesEmbedCommandGroup {
    #[clap(subcommand)]
    command: ImagesEmbedSubCommand,
}

#[derive(clap::Subcommand, Debug)]
pub enum ImagesEmbedSubCommand {
    /// Image files to their pooled features, as safetensors.
    ///
    /// One `[images, d]` tensor. The features are the model's pre-logits
    /// (timm's `num_features`), each image through the checkpoint's own eval
    /// transform.
    Run(Box<ImagesEmbedRunCommand>),

    /// The checkpoints bunsen knows by name: the image classifiers'.
    ///
    /// Each one's origin, and each of its files' path and whether it is
    /// cached.
    List(ModelListCommand<ImagesEmbedTask>),

    /// Brings every file of the named checkpoints into the weights cache.
    Fetch(ModelFetchCommand<ImagesEmbedTask>),
}

impl ImagesEmbedCommandGroup {
    /// Runs the command.
    pub fn run(&self) -> BunsenResult<()> {
        match &self.command {
            ImagesEmbedSubCommand::Run(cmd) => cmd.run(),
            ImagesEmbedSubCommand::List(cmd) => cmd.run(),
            ImagesEmbedSubCommand::Fetch(cmd) => cmd.run(),
        }
    }
}
