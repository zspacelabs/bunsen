//! # YOLO classifier pretrained providers

use alloc::{
    sync::Arc,
    vec,
    vec::Vec,
};

use crate::data::builds::BuildProvider;

/// The YOLO classification kit's name: its rows' `kit` tag.
pub const YOLO_CLS_KIT: &str = "yolo-cls";

/// The key of the checkpoint in a YOLO classifier's resource set.
pub use crate::data::builds::CHECKPOINT;

/// What the `yolo-cls` kit's loader implements, as a build catalog's contract:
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
    vec![Arc::new(
        crate::data::catalog::ProcessCatalog::expect_provider(YOLO_CLS_CATALOG_CONTRACT),
    )]
}

/// The kit's factory: [`default_yolo_cls_providers`] behind
/// [`YoloClassifierConstructConfig`](super::YoloClassifierConstructConfig).
///
/// # Errors
/// As [`BuildFactory::register`](crate::data::builds::BuildFactory::register),
/// if two of the defaults share a name, which the tests pin they do not.
pub fn default_yolo_cls_factory() -> crate::errors::BunsenResult<
    crate::data::builds::BuildFactory<super::YoloClassifierConstructConfig>,
> {
    crate::data::builds::BuildFactory::new().with_providers(default_yolo_cls_providers())
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;
    use crate::{
        data::builds::GEOMETRY,
        kits::images::{
            classification::yolo::YoloClassifierContractConfig,
            support::card::{
                LABEL_NAMES,
                LABELS,
            },
        },
    };

    /// Every row is `ultralytics/{name}`: it states a geometry that reads as
    /// the kit's config,
    /// binds `ImageNet`-1k's labels, and is the release file of its name,
    /// fp16, pinned, under the release's base, AGPL-3.0.
    #[test]
    fn test_every_row_is_a_pinned_release_file_with_a_stated_geometry() {
        let factory = default_yolo_cls_factory().unwrap();
        let rows = factory.list();
        assert_eq!(rows.len(), 15);
        for (_, row) in &rows {
            let name = &row.name;
            assert_eq!(name.segments()[0], "ultralytics", "{name}");
            let leaf = name.leaf();
            let map = &row.resource_set();
            map.validate().unwrap();
            assert_eq!(map.keys(), [CHECKPOINT, LABEL_NAMES, LABELS], "{name}");
            assert_eq!(map.get(LABELS).unwrap().name, "imagenet/synsets-1k");
            assert_eq!(map.get(LABEL_NAMES).unwrap().name, "imagenet/lemmas");
            let geometry = &row.args.get(GEOMETRY).expect("a stated geometry").value;
            serde_json::from_value::<YoloClassifierContractConfig>(geometry.clone())
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let checkpoint = map.get(CHECKPOINT).unwrap();
            assert_eq!(checkpoint.file, format!("{leaf}.pt"));
            assert_eq!(checkpoint.format.as_deref(), Some("pytorch"));
            assert!(checkpoint.sha256.is_some(), "{name}: pinned");
            assert_eq!(row.license.as_deref(), Some("agpl-3.0"), "{name}");
        }
    }
}
