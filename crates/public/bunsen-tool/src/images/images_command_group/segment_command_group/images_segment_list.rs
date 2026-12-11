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
            let factory = segmenter_factory()?;
            Ok(vec![ListSection {
                title: "segmentation".to_string(),
                default: DEFAULT_SEGMENTER.to_string(),
                providers: factory.providers().to_vec(),
                rows: factory.rows()?,
            }])
        })
    }
}
