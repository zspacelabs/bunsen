//! The `language decide` command group.

use bunsen::errors::BunsenResult;

use super::decide_run::DecideRunCommand;
use crate::{
    decide::LanguageDecideTask,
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
pub struct DecideCommandGroup {
    #[clap(subcommand)]
    command: DecideSubCommand,
}

#[derive(clap::Subcommand, Debug)]
pub enum DecideSubCommand {
    /// Answers a request's questions: one result per choice, in order.
    ///
    /// The request is a YAML or JSON document, from a file or stdin, of a
    /// `context` and its `choices`, each a `type` (`choice`, `score` or
    /// `noul`), a `question`, and its `options`.
    Run(Box<DecideRunCommand>),

    /// The checkpoints bunsen knows by name.
    ///
    /// Each one's origin, and each of its files' path in its repo and whether
    /// it is cached.
    List(ModelListCommand<LanguageDecideTask>),

    /// Brings every file of the named checkpoints into the weights cache.
    Fetch(ModelFetchCommand<LanguageDecideTask>),
}

impl DecideCommandGroup {
    /// Runs the command.
    pub fn run(&self) -> BunsenResult<()> {
        match &self.command {
            DecideSubCommand::Run(cmd) => cmd.run(),
            DecideSubCommand::List(cmd) => cmd.run(),
            DecideSubCommand::Fetch(cmd) => cmd.run(),
        }
    }
}
