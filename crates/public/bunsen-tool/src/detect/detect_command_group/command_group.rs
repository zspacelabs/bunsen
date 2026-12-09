//! The `detect` command group.

use bunsen::errors::BunsenResult;

use super::{
    detect_fetch::DetectFetchCommand,
    detect_list::DetectListCommand,
    detect_run::DetectRunCommand,
};

/// `bunsen-tool detect`'s commands: image files to the objects in them with a
/// pretrained detector (`detect run`); `detect list` and `detect fetch` are
/// its checkpoints'.
#[derive(clap::Args, Debug)]
pub struct DetectCommandGroup {
    #[clap(subcommand)]
    command: DetectSubCommand,
}

#[derive(clap::Subcommand, Debug)]
pub enum DetectSubCommand {
    /// Detects objects in image files: each one's boxes, best first.
    ///
    /// Each image goes through the checkpoint's own eval transform (a
    /// YOLO detector's letterbox), and each box comes back in the image's
    /// own pixels.
    Run(Box<DetectRunCommand>),

    /// The checkpoints bunsen knows by name.
    ///
    /// Each one's origin, and each of its files' path and whether it is
    /// cached.
    List(DetectListCommand),

    /// Brings every file of the named checkpoints into the weights cache.
    Fetch(DetectFetchCommand),
}

impl DetectCommandGroup {
    /// Runs the command.
    pub fn run(&self) -> BunsenResult<()> {
        match &self.command {
            DetectSubCommand::Run(cmd) => cmd.run(),
            DetectSubCommand::List(cmd) => cmd.run(),
            DetectSubCommand::Fetch(cmd) => cmd.run(),
        }
    }
}
