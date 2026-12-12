//! `speech speak list`.

use bunsen::errors::BunsenResult;

use crate::{
    support::{
        ListArgs,
        ListSection,
    },
    tts::TtsFamily,
};

/// Lists the TTS families' checkpoints, by family.
#[derive(clap::Args, Debug)]
pub struct TtsListCommand {
    #[clap(flatten)]
    list: ListArgs,

    /// The family whose checkpoints are listed; every family's when omitted.
    #[arg(long, value_enum)]
    family: Option<TtsFamily>,
}

impl TtsListCommand {
    pub fn run(&self) -> BunsenResult<()> {
        let families = match self.family {
            Some(family) => vec![family],
            None => TtsFamily::ALL.to_vec(),
        };
        self.list.run(|| {
            families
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
