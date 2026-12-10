//! The `images` command group.

use bunsen::errors::BunsenResult;

use super::*;

/// `bunsen-tool images`'s commands, one per task: `images classify
/// <run|list|fetch>` (top classes), `images embed run` (pooled features),
/// `images detect <run|list|fetch>` (objects), `images segment
/// <run|list|fetch>` (a class per pixel) and `images depth <run|list|fetch>`
/// (a depth per pixel).
#[derive(clap::Args, Debug)]
pub struct ImagesCommandGroup {
    #[clap(subcommand)]
    command: ImagesSubCommand,
}

#[derive(clap::Subcommand, Debug)]
pub enum ImagesSubCommand {
    /// Image classification with a timm, torchvision or YOLO checkpoint.
    ///
    /// Image files to their top classes, each through the checkpoint's own
    /// eval transform (`images classify run`); and the checkpoints (`images
    /// classify list`, `images classify fetch`).
    Classify(ImagesClassifyCommandGroup),

    /// Image features with a timm, torchvision or YOLO checkpoint.
    ///
    /// Image files to their pooled features, written as safetensors (`images
    /// embed run`).
    Embed(ImagesEmbedCommandGroup),

    /// Object detection with a YOLO detector.
    ///
    /// Image files to the objects in them, each a class, a score and a box in
    /// the image's pixels (`images detect run`); and the checkpoints (`images
    /// detect list`, `images detect fetch`).
    Detect(ImagesDetectCommandGroup),

    /// Semantic segmentation with a YOLO segmenter.
    ///
    /// Image files to a class per pixel, summarised per image and written as
    /// class map images (`images segment run`); and the checkpoints (`images
    /// segment list`, `images segment fetch`).
    Segment(ImagesSegmentCommandGroup),

    /// Depth estimation with a YOLO depth estimator.
    ///
    /// Image files to a depth per pixel in metres, summarised per image and
    /// written as depth map files (`images depth run`); and the checkpoints
    /// (`images depth list`, `images depth fetch`).
    Depth(ImagesDepthCommandGroup),
}

impl ImagesCommandGroup {
    /// Runs the command.
    pub fn run(&self) -> BunsenResult<()> {
        match &self.command {
            ImagesSubCommand::Classify(cmd) => cmd.run(),
            ImagesSubCommand::Embed(cmd) => cmd.run(),
            ImagesSubCommand::Detect(cmd) => cmd.run(),
            ImagesSubCommand::Segment(cmd) => cmd.run(),
            ImagesSubCommand::Depth(cmd) => cmd.run(),
        }
    }
}
