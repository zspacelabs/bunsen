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
            let listing = kit.listing()?;
            Ok(vec![ListSection {
                title: kit.name().to_string(),
                default: kit.default_model().to_string(),
                providers: listing.providers,
                rows: listing
                    .rows
                    .into_iter()
                    .map(|(provider, row)| (format!("{provider}:{}", row.name), row))
                    .collect(),
            }])
        })
    }
}
