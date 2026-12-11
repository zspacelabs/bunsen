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
            let factory = detector_factory()?;
            Ok(vec![ListSection {
                title: "detection".to_string(),
                default: DEFAULT_DETECTOR.to_string(),
                providers: factory.providers().to_vec(),
                rows: factory.rows()?,
            }])
        })
    }
}
