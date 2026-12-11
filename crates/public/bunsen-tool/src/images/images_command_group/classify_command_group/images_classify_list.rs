//! `images classify list`.

use bunsen::errors::BunsenResult;

use crate::{
    images::DEFAULT_IMAGE_MODEL,
    support::{
        ListArgs,
        ListSection,
    },
};

/// Lists the checkpoints.
#[derive(clap::Args, Debug)]
pub struct ImagesClassifyListCommand {
    #[clap(flatten)]
    list: ListArgs,
}

impl ImagesClassifyListCommand {
    /// Prints the checkpoints.
    pub fn run(&self) -> BunsenResult<()> {
        self.list.run(|| {
            bunsen::kits::images::classification::pretrained::image_kit_factories()?
                .iter()
                .map(|kit| {
                    Ok(ListSection {
                        title: kit.kit().to_string(),
                        default: DEFAULT_IMAGE_MODEL.to_string(),
                        providers: kit.providers(),
                        rows: kit.rows()?,
                    })
                })
                .collect()
        })
    }
}
