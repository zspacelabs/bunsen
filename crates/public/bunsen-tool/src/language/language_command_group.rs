//! The `language` command group.

use bunsen::errors::BunsenResult;

use crate::language::{
    LanguageProbeCommand,
    chat::LanguageChatCommandGroup,
    decide::LanguageDecideCommandGroup,
    generate::LanguageGenerateCommandGroup,
};

/// `bunsen-tool language`'s task groups, `chat`, `generate` and `decide`,
/// and `probe`.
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
    /// A Llama 3.2 Vision (`--family mllama`) chats in text alone.
    Chat(Box<LanguageChatCommandGroup>),

    /// A text continued by a base model: a prompt in, its continuation out.
    ///
    /// Any text family's checkpoint (Olmicro, and its training checkpoints as
    /// `row@revision`; a Llama, Qwen or Gemma; a Llama 3.2 Vision, its text
    /// alone), no chat template
    /// (`generate run`), and the checkpoints (`generate list`, `generate
    /// fetch`).
    Generate(Box<LanguageGenerateCommandGroup>),

    /// Typed questions about a context, answered by a Laya decision model.
    ///
    /// Answered with calibrated probabilities: a request (YAML or JSON) in
    /// (`decide run`), one result per question out; and the checkpoints
    /// (`decide list`, `decide fetch`).
    Decide(LanguageDecideCommandGroup),

    /// A catalog extension for a Hub repo's language model.
    ///
    /// Its build, pinned at a commit, its files bound to its kit's contract,
    /// and its class's probes run; checked over the catalog, then written to
    /// stdout or `-o`, to load with `--catalog-ext-path`.
    Probe(LanguageProbeCommand),
}

impl LanguageCommandGroup {
    pub fn run(&self) -> BunsenResult<()> {
        match &self.command {
            LanguageSubCommand::Chat(cmd) => cmd.run(),
            LanguageSubCommand::Generate(cmd) => cmd.run(),
            LanguageSubCommand::Decide(cmd) => cmd.run(),
            LanguageSubCommand::Probe(cmd) => cmd.run(),
        }
    }
}
