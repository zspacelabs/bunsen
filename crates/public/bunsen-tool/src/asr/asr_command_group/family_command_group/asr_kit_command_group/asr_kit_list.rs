//! `asr family <family> list` and `asr diarize list`.

use bunsen::errors::BunsenResult;

use crate::{
    asr::AsrKit,
    support::{
        ListArgs,
        ListSection,
    },
};

/// Lists the models `--model` can name, their licences, their presets, and
/// their files, and whether each file is cached.
#[derive(clap::Args, Debug)]
pub struct AsrKitListCommand {
    #[clap(flatten)]
    list: ListArgs,
}

impl AsrKitListCommand {
    pub fn run(
        &self,
        kit: AsrKit,
    ) -> BunsenResult<()> {
        self.list.run(|| {
            Ok(vec![ListSection::of(
                kit.name(),
                kit.default_model(),
                kit.kit()?.as_ref(),
            )?])
        })
    }
}
