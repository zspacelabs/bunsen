//! `chat list`.

use bunsen::errors::BunsenResult;

use crate::{
    chat::ChatModelFamily,
    support::{
        ListArgs,
        ListSection,
    },
};

/// Lists checkpoints: every family's under `chat list`, one family's under
/// `chat family <family> list`.
#[derive(clap::Args, Debug)]
pub struct ChatListCommand {
    #[clap(flatten)]
    list: ListArgs,
}

impl ChatListCommand {
    /// Prints each of `families`' checkpoints, as
    /// [`ListArgs::run`](crate::support::ListArgs::run) does.
    pub fn run(
        &self,
        families: &[ChatModelFamily],
    ) -> BunsenResult<()> {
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
