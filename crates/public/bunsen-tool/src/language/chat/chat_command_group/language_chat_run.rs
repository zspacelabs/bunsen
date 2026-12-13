//! `language chat run`.

use bunsen::errors::BunsenResult;
use bunsen_app::choose::run_model_help;

use crate::{
    language::chat::{
        ChatGenerateFlags,
        ChatThinkFlags,
        LanguageChatTask,
    },
    support::{
        ModelTask,
        log_build,
        text_or_stdin,
    },
};

/// Answers one prompt.
#[derive(clap::Args, Debug)]
#[command(after_long_help = run_model_help(<LanguageChatTask as ModelTask>::EXAMPLES))]
pub struct LanguageChatRunCommand {
    #[clap(flatten)]
    flags: ChatGenerateFlags,

    #[clap(flatten)]
    think: ChatThinkFlags,

    /// The prompt; stdin when omitted.
    prompt: Option<String>,
}

impl LanguageChatRunCommand {
    /// Answers the prompt with `--family`'s checkpoint, or without it
    /// whichever `--model` names; first, `--select-help` and `--model list`
    /// ([`ChooseArgs::answer_early`](crate::support::ChooseArgs::answer_early)).
    pub fn run(&self) -> BunsenResult<()> {
        let family = self.flags.family;
        if self.flags.answer_early(family, &self.think.presets())? {
            return Ok(());
        }
        let prompt = text_or_stdin(self.prompt.as_deref())?;
        let prompt = prompt.trim_end();
        let (device, chat, model, build) = self.flags.load(family, &self.think.presets())?;
        log_build(&model, &build);
        self.flags
            .run_once(&chat, &self.think, &device, &model, prompt)?;
        drop(chat);
        device.close()
    }
}
