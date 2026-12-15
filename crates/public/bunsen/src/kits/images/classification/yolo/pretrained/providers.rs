//! # YOLO classifier pretrained providers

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
        classification::yolo::YoloClassifierContractConfig,
        support::ultralytics::ultralytics_providers,
    },
};

/// The YOLO classification kit's name: its rows' `kit` tag.
pub const YOLO_CLS_KIT: &str = "yolo_cls";

/// The key of the checkpoint in a YOLO classifier's resource set.
pub use crate::data::builds::CHECKPOINT;

/// What the `yolo_cls` kit's loader implements, as a build catalog's contract:
/// `contract.yml`, gathered by
/// [`kit_catalog_contracts`](crate::kits::support::pretrained::catalog_contracts::kit_catalog_contracts).
pub const YOLO_CLS_CONTRACT: &str = include_str!("contract.yml");

/// The contract the kit's loader implements, by its name in the built-in
/// catalog's `$contracts`: the kit's `catalog:` rows are its builds.
pub const YOLO_CLS_CATALOG_CONTRACT: &str = "yolo-classifier";

/// The kit's compiled-in providers: the catalog provider of its rows
/// (`ultralytics/yolov8n-cls`), each a release file in the geometry it
/// states.
pub fn default_yolo_cls_providers() -> Vec<Arc<dyn BuildProvider>> {
    ultralytics_providers::<YoloClassifierContractConfig>()
}

/// The kit's factory: [`default_yolo_cls_providers`] behind
/// [`YoloClassifierConstructConfig`](super::YoloClassifierConstructConfig).
///
/// # Errors
/// As [`BuildFactory::register`](crate::data::builds::BuildFactory::register),
/// if two of the defaults share a name, which the tests pin they do not.
pub fn default_yolo_cls_factory() -> BunsenResult<BuildFactory<super::YoloClassifierConstructConfig>>
{
    BuildFactory::new().with_providers(default_yolo_cls_providers())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kits::images::support::{
        card::{
            LABEL_NAMES,
            LABELS,
        },
        ultralytics::testing::assert_ultralytics_rows,
    };

    /// Every row is `ultralytics/{name}`: it states a geometry that reads as
    /// the kit's config,
    /// binds `ImageNet`-1k's labels, and is the release file of its name,
    /// fp16, pinned, under the release's base, AGPL-3.0.
    #[test]
    fn test_every_row_is_a_pinned_release_file_with_a_stated_geometry() {
        let rows = assert_ultralytics_rows::<YoloClassifierContractConfig>(
            &default_yolo_cls_factory().unwrap(),
            15,
            &[CHECKPOINT, LABEL_NAMES, LABELS],
        );
        for (name, row) in &rows {
            let map = row.resource_set();
            assert_eq!(
                map.get(LABELS).unwrap().name,
                "imagenet/synsets-1k",
                "{name}"
            );
            assert_eq!(
                map.get(LABEL_NAMES).unwrap().name,
                "imagenet/lemmas",
                "{name}"
            );
        }
    }
}
