//! `images depth list`.

use bunsen::errors::BunsenResult;

use crate::{
    images::{
        DEFAULT_DEPTH_ESTIMATOR,
        depth_estimator_factory,
    },
    support::{
        ListArgs,
        ListSection,
    },
};

/// Lists the checkpoints.
#[derive(clap::Args, Debug)]
pub struct ImagesDepthListCommand {
    #[clap(flatten)]
    list: ListArgs,
}

impl ImagesDepthListCommand {
    /// Prints the checkpoints.
    pub fn run(&self) -> BunsenResult<()> {
        self.list.run(|| {
            let factory = depth_estimator_factory()?;
            Ok(vec![ListSection {
                title: "depth".to_string(),
                default: DEFAULT_DEPTH_ESTIMATOR.to_string(),
                providers: factory.providers().to_vec(),
                rows: factory.rows()?,
            }])
        })
    }
}
