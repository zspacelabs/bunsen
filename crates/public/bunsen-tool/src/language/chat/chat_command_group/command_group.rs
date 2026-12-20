//! The `language chat` command group.

use bunsen::errors::BunsenResult;

use super::{
    language_chat_repl::LanguageChatReplCommand,
    language_chat_run::LanguageChatRunCommand,
};
use crate::{
    language::chat::LanguageChatTask,
    support::{
        ModelFetchCommand,
        ModelListCommand,
    },
};

/// `bunsen-tool language chat`'s commands: `<list|fetch|run|repl>`, over a
/// checkpoint of any family by its name, or with `--family`, one family's,
/// its own default by default.
#[derive(clap::Args, Debug)]
pub struct LanguageChatCommandGroup {
    #[clap(subcommand)]
    command: LanguageChatSubCommand,
}

#[derive(clap::Subcommand, Debug)]
pub(super) enum LanguageChatSubCommand {
    /// The checkpoints bunsen knows by name, by family.
    ///
    /// Each one's origin, and each of its files' path in its repo and whether
    /// it is cached.
    List(ModelListCommand<LanguageChatTask>),

    /// Brings every file of the named checkpoints into the weights cache.
    ///
    /// Each name is its own family's, or `--family`'s.
    Fetch(ModelFetchCommand<LanguageChatTask>),

    /// Answers one prompt, from the command line or stdin.
    ///
    /// The checkpoint is the one `--model` names, of whichever family, or
    /// `--family`'s default.
    Run(Box<LanguageChatRunCommand>),

    /// Holds a conversation on stdin: `/reset` starts over, `/quit` leaves.
    ///
    /// The checkpoint is the one `--model` names, of whichever family, or
    /// `--family`'s default; end of input leaves too.
    Repl(Box<LanguageChatReplCommand>),
}

impl LanguageChatCommandGroup {
    /// Runs the command.
    pub fn run(&self) -> BunsenResult<()> {
        match &self.command {
            LanguageChatSubCommand::List(cmd) => cmd.run(),
            LanguageChatSubCommand::Fetch(cmd) => cmd.run(),
            LanguageChatSubCommand::Run(cmd) => cmd.run(),
            LanguageChatSubCommand::Repl(cmd) => cmd.run(),
        }
    }
}
