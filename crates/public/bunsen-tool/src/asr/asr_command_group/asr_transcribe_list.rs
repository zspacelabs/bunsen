//! `speech transcribe list`.

use bunsen::errors::BunsenResult;

use crate::{
    asr::{
        AsrFamily,
        AsrKit,
    },
    support::{
        ListArgs,
        ListSection,
    },
};

/// Lists the models `--model` can name, by family: their licences, their
/// presets, and their files, and whether each file is cached.
#[derive(clap::Args, Debug)]
pub struct AsrTranscribeListCommand {
    #[clap(flatten)]
    list: ListArgs,

    /// The family whose models are listed; every family's when omitted.
    #[arg(long, value_enum)]
    family: Option<AsrFamily>,
}

impl AsrTranscribeListCommand {
    pub fn run(&self) -> BunsenResult<()> {
        let families = match self.family {
            Some(family) => vec![family],
            None => AsrFamily::ALL.to_vec(),
        };
        self.list.run(|| {
            families
                .iter()
                .map(|&family| {
                    let kit = AsrKit::Asr(family);
                    ListSection::of(kit.name(), kit.default_model(), kit.kit()?.as_ref())
                })
                .collect()
        })
    }
}
