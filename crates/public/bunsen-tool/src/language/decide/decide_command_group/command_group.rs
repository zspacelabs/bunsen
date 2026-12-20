//! The `language decide` command group.

use bunsen::errors::BunsenResult;

use super::language_decide_run::LanguageDecideRunCommand;
use crate::{
    language::decide::LanguageDecideTask,
    support::{
        ModelFetchCommand,
        ModelListCommand,
    },
};

/// `bunsen-tool language decide`'s commands: typed questions about a
/// context, answered with calibrated probabilities by a Laya decision model.
/// `run` reads a request (YAML or JSON: a `context` and its `choices`) and
/// writes one result per choice; `list` and `fetch` are its checkpoints'.
#[derive(clap::Args, Debug)]
pub struct LanguageDecideCommandGroup {
    #[clap(subcommand)]
    command: LanguageDecideSubCommand,
}

#[derive(clap::Subcommand, Debug)]
pub enum LanguageDecideSubCommand {
    /// Answers a request's questions: one result per choice, in order.
    ///
    /// The request is a YAML or JSON document, from a file or stdin, of a
    /// `context` and its `choices`, each a `type` (`choice`, `score` or
    /// `noul`), a `question`, and its `options`.
    Run(Box<LanguageDecideRunCommand>),

    /// The checkpoints bunsen knows by name.
    ///
    /// Each one's origin, and each of its files' path in its repo and whether
    /// it is cached.
    List(ModelListCommand<LanguageDecideTask>),

    /// Brings every file of the named checkpoints into the weights cache.
    Fetch(ModelFetchCommand<LanguageDecideTask>),
}

impl LanguageDecideCommandGroup {
    /// Runs the command.
    pub fn run(&self) -> BunsenResult<()> {
        match &self.command {
            LanguageDecideSubCommand::Run(cmd) => cmd.run(),
            LanguageDecideSubCommand::List(cmd) => cmd.run(),
            LanguageDecideSubCommand::Fetch(cmd) => cmd.run(),
        }
    }
}
