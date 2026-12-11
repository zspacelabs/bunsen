//! `images <task> list`.

use bunsen::errors::BunsenResult;

use crate::{
    images::ImageTask,
    support::{
        ListArgs,
        ListSection,
    },
};

/// Lists an image task's checkpoints, kit by kit.
#[derive(clap::Args, Debug)]
pub struct ImagesModelListCommand {
    #[clap(flatten)]
    list: ListArgs,
}

impl ImagesModelListCommand {
    /// Prints `task`'s checkpoints, a section per kit.
    pub fn run(
        &self,
        task: ImageTask,
    ) -> BunsenResult<()> {
        self.list.run(|| {
            task.kits()?
                .iter()
                .map(|kit| ListSection::of(kit.kit(), task.default_model(), kit.as_ref()))
                .collect()
        })
    }
}
