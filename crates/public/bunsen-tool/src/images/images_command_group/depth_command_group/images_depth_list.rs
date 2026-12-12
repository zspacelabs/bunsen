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
            Ok(vec![ListSection::of(
                "depth",
                DEFAULT_DEPTH_ESTIMATOR,
                &depth_estimator_factory()?,
            )?])
        })
    }
}
