//! `tts list`.

use bunsen::errors::BunsenResult;

use crate::{
    support::{
        ListArgs,
        ListSection,
    },
    tts::TtsFamily,
};

/// Lists every TTS family's checkpoints.
#[derive(clap::Args, Debug)]
pub struct TtsListCommand {
    #[clap(flatten)]
    list: ListArgs,
}

impl TtsListCommand {
    pub fn run(&self) -> BunsenResult<()> {
        self.list.run(|| {
            TtsFamily::ALL
                .into_iter()
                .map(|family| {
                    ListSection::of(
                        family.name(),
                        family.default_model(),
                        family.kit()?.as_ref(),
                    )
                })
                .collect()
        })
    }
}
