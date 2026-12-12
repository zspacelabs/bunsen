//! `language chat list`.

use bunsen::errors::BunsenResult;

use crate::{
    chat::LmFamily,
    support::{
        ListArgs,
        ListSection,
    },
};

/// Lists checkpoints, by family.
#[derive(clap::Args, Debug)]
pub struct ChatListCommand {
    #[clap(flatten)]
    list: ListArgs,

    /// The family whose checkpoints are listed; every family's when omitted.
    #[arg(long, value_enum)]
    family: Option<LmFamily>,
}

impl ChatListCommand {
    /// Prints `--family`'s checkpoints, or every family's, as
    /// [`ListArgs::run`](crate::support::ListArgs::run) does.
    pub fn run(&self) -> BunsenResult<()> {
        let families = match self.family {
            Some(family) => vec![family],
            None => LmFamily::ALL.to_vec(),
        };
        self.list.run(|| {
            families
                .iter()
                .map(|&family| {
                    Ok(ListSection {
                        title: family.name().to_string(),
                        default: family.default_model().to_string(),
                        providers: family.providers()?,
                        rows: family.rows()?,
                    })
                })
                .collect()
        })
    }
}
