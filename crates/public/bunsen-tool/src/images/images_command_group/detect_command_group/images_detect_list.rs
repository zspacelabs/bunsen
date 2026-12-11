//! `images detect list`.

use bunsen::errors::BunsenResult;

use crate::{
    images::{
        DEFAULT_DETECTOR,
        detector_factory,
    },
    support::{
        ListArgs,
        ListSection,
    },
};

/// Lists the checkpoints.
#[derive(clap::Args, Debug)]
pub struct ImagesDetectListCommand {
    #[clap(flatten)]
    list: ListArgs,
}

impl ImagesDetectListCommand {
    /// Prints the checkpoints.
    pub fn run(&self) -> BunsenResult<()> {
        self.list.run(|| {
            Ok(vec![ListSection::of(
                "detection",
                DEFAULT_DETECTOR,
                &detector_factory()?,
            )?])
        })
    }
}
