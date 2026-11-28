//! `chat run`.

use std::io::Read;

use bunsen::errors::{
    BunsenResult,
    sys_at,
};

use crate::{
    chat::{
        ChatGenerateFlags,
        ChatModelFamily,
        ChatModelFamilyFlags,
    },
    support::log_build,
};

/// Answers one prompt; `F` is the family's own generation flags.
#[derive(clap::Args, Debug)]
pub struct ChatRunCommand<F: clap::Args> {
    #[clap(flatten)]
    flags: ChatGenerateFlags,

    #[clap(flatten)]
    family: F,

    /// The prompt; stdin when omitted.
    prompt: Option<String>,
}

impl<F: ChatModelFamilyFlags> ChatRunCommand<F> {
    /// Answers the prompt with `family`'s checkpoint, or outside `family`
    /// whichever `--model` names; first, `--select-help` and `--model list`
    /// ([`ChooseArgs::answer_early`](crate::support::ChooseArgs::answer_early)).
    pub fn run(
        &self,
        family: Option<ChatModelFamily>,
    ) -> BunsenResult<()> {
        if self.flags.answer_early(family, &self.family.presets())? {
            return Ok(());
        }
        let prompt = match &self.prompt {
            Some(prompt) => prompt.clone(),
            None => {
                let mut text = String::new();
                std::io::stdin()
                    .read_to_string(&mut text)
                    .map_err(sys_at("read", "stdin"))?;
                text
            }
        };
        let prompt = prompt.trim_end();
        let (device, chat, model, build) = self.flags.load(family, &self.family.presets())?;
        log_build(&model, &build);
        self.flags
            .run_once(&chat, &self.family, &device, &model, prompt)?;
        drop(chat);
        device.close()
    }
}
