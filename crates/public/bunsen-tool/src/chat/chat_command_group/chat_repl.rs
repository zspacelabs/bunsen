//! `language chat repl`.

use bunsen::errors::BunsenResult;

use crate::{
    chat::{
        ChatGenerateFlags,
        ChatThinkFlags,
    },
    support::log_build,
};

/// Holds a conversation on stdin.
#[derive(clap::Args, Debug)]
pub struct ChatReplCommand {
    #[clap(flatten)]
    flags: ChatGenerateFlags,

    #[clap(flatten)]
    think: ChatThinkFlags,
}

impl ChatReplCommand {
    /// Holds a conversation with `--family`'s checkpoint, or without it
    /// whichever `--model` names; first, `--select-help` and `--model list`
    /// ([`ChooseArgs::answer_early`](crate::support::ChooseArgs::answer_early)).
    pub fn run(&self) -> BunsenResult<()> {
        let family = self.flags.family;
        if self.flags.answer_early(family, &self.think.presets())? {
            return Ok(());
        }
        let (device, chat, model, build) = self.flags.load(family, &self.think.presets())?;
        log_build(&model, &build);
        eprintln!("# {build}");
        eprintln!("# /quit to exit");
        self.flags.converse(&chat, &self.think, &device, &model)?;
        drop(chat);
        device.close()
    }
}
