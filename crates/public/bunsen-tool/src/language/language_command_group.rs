//! The `language` command group.

use bunsen::errors::BunsenResult;

use crate::{
    chat::ChatCommandGroup,
    decide::DecideCommandGroup,
    generate::GenerateCommandGroup,
};

/// `bunsen-tool language`'s task groups: `chat`, `generate` and `decide`.
#[derive(clap::Args, Debug)]
pub struct LanguageCommandGroup {
    #[clap(subcommand)]
    command: LanguageSubCommand,
}

#[derive(clap::Subcommand, Debug)]
enum LanguageSubCommand {
    /// Chat with a Qwen3, Qwen3.5, Gemma, Llama, nanochat or `OLMoE`
    /// checkpoint.
    ///
    /// One prompt (`chat run`), a conversation (`chat repl`), and the
    /// checkpoints (`chat list`, `chat fetch`); `--family` for one family's.
    Chat(Box<ChatCommandGroup>),

    /// A text continued by a base model: a prompt in, its continuation out.
    ///
    /// Any text family's checkpoint (Olmicro, and its training checkpoints as
    /// `row@revision`; a Llama, Qwen or Gemma), no chat template
    /// (`generate run`), and the checkpoints (`generate list`, `generate
    /// fetch`).
    Generate(Box<GenerateCommandGroup>),

    /// Typed questions about a context, answered by a Laya decision model.
    ///
    /// Answered with calibrated probabilities: a request (YAML or JSON) in
    /// (`decide run`), one result per question out; and the checkpoints
    /// (`decide list`, `decide fetch`).
    Decide(DecideCommandGroup),
}

impl LanguageCommandGroup {
    pub fn run(&self) -> BunsenResult<()> {
        match &self.command {
            LanguageSubCommand::Chat(cmd) => cmd.run(),
            LanguageSubCommand::Generate(cmd) => cmd.run(),
            LanguageSubCommand::Decide(cmd) => cmd.run(),
        }
    }
}
