//! The `generate` command group.

use bunsen::errors::BunsenResult;

use super::generate_run::GenerateRunCommand;
use crate::{
    generate::LanguageGenerateTask,
    support::{
        ModelFetchCommand,
        ModelListCommand,
    },
};

/// `bunsen-tool language generate`'s commands: a text continued by a base
/// model (`run`), and the checkpoints that continue text (`list`, `fetch`).
#[derive(clap::Args, Debug)]
pub struct GenerateCommandGroup {
    #[clap(subcommand)]
    command: GenerateSubCommand,
}

#[derive(clap::Subcommand, Debug)]
pub enum GenerateSubCommand {
    /// Continues a text, from the command line or stdin.
    ///
    /// Any text family's checkpoint, no chat template: Olmicro's 275M by
    /// default.
    Run(Box<GenerateRunCommand>),

    /// Lists the checkpoints that continue text, by family.
    ///
    /// Each one's origin, and each of its files' path in its repo and whether
    /// it is cached.
    List(ModelListCommand<LanguageGenerateTask>),

    /// Brings every file of the named checkpoints into the weights cache.
    Fetch(ModelFetchCommand<LanguageGenerateTask>),
}

impl GenerateCommandGroup {
    pub fn run(&self) -> BunsenResult<()> {
        match &self.command {
            GenerateSubCommand::Run(cmd) => cmd.run(),
            GenerateSubCommand::List(cmd) => cmd.run(),
            GenerateSubCommand::Fetch(cmd) => cmd.run(),
        }
    }
}
