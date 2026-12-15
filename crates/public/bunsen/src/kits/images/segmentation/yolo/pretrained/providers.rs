//! # YOLO semantic segmenter pretrained providers

use alloc::{
    sync::Arc,
    vec::Vec,
};

use crate::{
    data::builds::{
        BuildFactory,
        BuildProvider,
    },
    errors::BunsenResult,
    kits::images::{
        segmentation::yolo::YoloSemanticSegmenterContractConfig,
        support::ultralytics::ultralytics_providers,
    },
};

/// The YOLO semantic segmentation kit's name: its rows' `kit` tag.
pub const YOLO_SEM_KIT: &str = "yolo_sem";

/// The key of the checkpoint in a YOLO semantic segmenter's resource set.
pub use crate::data::builds::CHECKPOINT;

/// What the `yolo_sem` kit's loader implements, as a build catalog's contract:
/// `contract.yml`, gathered by
/// [`kit_catalog_contracts`](crate::kits::support::pretrained::catalog_contracts::kit_catalog_contracts).
pub const YOLO_SEM_CONTRACT: &str = include_str!("contract.yml");

/// The contract the kit's loader implements, by its name in the built-in
/// catalog's `$contracts`: the kit's `catalog:` rows are its builds.
pub const YOLO_SEM_CATALOG_CONTRACT: &str = "yolo-semantic-segmenter";

/// The semantic segmenter a caller loads when it names none.
pub const DEFAULT_YOLO_SEM_MODEL: &str = "ultralytics/yolo26n-sem";

/// The kit's compiled-in providers: the catalog provider of its rows
/// (`ultralytics/yolo26n-sem`), each a release file in the geometry it
/// states.
pub fn default_yolo_sem_providers() -> Vec<Arc<dyn BuildProvider>> {
    ultralytics_providers::<YoloSemanticSegmenterContractConfig>()
}

/// The kit's factory: [`default_yolo_sem_providers`] behind
/// [`YoloSemanticSegmenterConstructConfig`](super::YoloSemanticSegmenterConstructConfig).
///
/// # Errors
/// As [`BuildFactory::register`](crate::data::builds::BuildFactory::register),
/// if two of the defaults share a name, which the tests pin they do not.
pub fn default_yolo_sem_factory()
-> BunsenResult<BuildFactory<super::YoloSemanticSegmenterConstructConfig>> {
    BuildFactory::new().with_providers(default_yolo_sem_providers())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kits::images::support::ultralytics::testing::assert_ultralytics_rows;

    /// Every row is `ultralytics/{name}`: it states a geometry that reads as
    /// the kit's config,
    /// and is the release file of its name, fp16, pinned, AGPL-3.0 (its
    /// class names are the file's own).
    #[test]
    fn test_every_row_is_a_pinned_release_file_with_a_stated_geometry() {
        assert_ultralytics_rows::<YoloSemanticSegmenterContractConfig>(
            &default_yolo_sem_factory().unwrap(),
            5,
            &[CHECKPOINT],
        );
    }
}
