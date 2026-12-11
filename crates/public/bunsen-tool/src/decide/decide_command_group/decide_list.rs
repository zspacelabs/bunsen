//! `language decide list`.

use bunsen::{
    errors::BunsenResult,
    kits::language::decision::laya::pretrained::{
        DEFAULT_LAYA_MODEL,
        default_laya_factory,
    },
};

use crate::support::{
    ListArgs,
    ListSection,
};

/// Lists the checkpoints.
#[derive(clap::Args, Debug)]
pub struct DecideListCommand {
    #[clap(flatten)]
    list: ListArgs,
}

impl DecideListCommand {
    pub fn run(&self) -> BunsenResult<()> {
        self.list.run(|| {
            Ok(vec![ListSection::of(
                "laya",
                DEFAULT_LAYA_MODEL,
                &default_laya_factory()?,
            )?])
        })
    }
}
