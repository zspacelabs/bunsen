//! The `language generate` command group.

use bunsen::errors::BunsenResult;

use super::language_generate_run::LanguageGenerateRunCommand;
use crate::{
    language::generate::LanguageGenerateTask,
    support::{
        ModelFetchCommand,
        ModelListCommand,
    },
};

/// `bunsen-tool language generate`'s commands: a text continued by a base
/// model (`run`), and the checkpoints that continue text (`list`, `fetch`).
#[derive(clap::Args, Debug)]
pub struct LanguageGenerateCommandGroup {
    #[clap(subcommand)]
    command: LanguageGenerateSubCommand,
}

#[derive(clap::Subcommand, Debug)]
pub enum LanguageGenerateSubCommand {
    /// Continues a text, from the command line or stdin.
    ///
    /// Any text family's checkpoint, no chat template: Olmicro's 275M by
    /// default.
    Run(Box<LanguageGenerateRunCommand>),

    /// Lists the checkpoints that continue text, by family.
    ///
    /// Each one's origin, and each of its files' path in its repo and whether
    /// it is cached.
    List(ModelListCommand<LanguageGenerateTask>),

    /// Brings every file of the named checkpoints into the weights cache.
    Fetch(ModelFetchCommand<LanguageGenerateTask>),
}

impl LanguageGenerateCommandGroup {
    pub fn run(&self) -> BunsenResult<()> {
        match &self.command {
            LanguageGenerateSubCommand::Run(cmd) => cmd.run(),
            LanguageGenerateSubCommand::List(cmd) => cmd.run(),
            LanguageGenerateSubCommand::Fetch(cmd) => cmd.run(),
        }
    }
}
