//! `decide list`.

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
            let factory = default_laya_factory()?;
            Ok(vec![ListSection {
                title: "laya".to_string(),
                default: DEFAULT_LAYA_MODEL.to_string(),
                providers: factory.providers().to_vec(),
                rows: factory.rows()?,
            }])
        })
    }
}
