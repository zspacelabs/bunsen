//! The `images embed` command group.

use bunsen::errors::BunsenResult;

use super::images_embed_run::ImagesEmbedRunCommand;

/// `bunsen-tool images embed`'s commands: image files to their pooled features
/// with a pretrained image model (`images embed run`).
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
}

impl ImagesEmbedCommandGroup {
    /// Runs the command.
    pub fn run(&self) -> BunsenResult<()> {
        match &self.command {
            ImagesEmbedSubCommand::Run(cmd) => cmd.run(),
        }
    }
}
