//! `images segment list`.

use bunsen::errors::BunsenResult;

use crate::{
    images::{
        DEFAULT_SEGMENTER,
        segmenter_factory,
    },
    support::{
        ListArgs,
        ListSection,
    },
};

/// Lists the checkpoints.
#[derive(clap::Args, Debug)]
pub struct ImagesSegmentListCommand {
    #[clap(flatten)]
    list: ListArgs,
}

impl ImagesSegmentListCommand {
    /// Prints the checkpoints.
    pub fn run(&self) -> BunsenResult<()> {
        self.list.run(|| {
            Ok(vec![ListSection::of(
                "segmentation",
                DEFAULT_SEGMENTER,
                &segmenter_factory()?,
            )?])
        })
    }
}
