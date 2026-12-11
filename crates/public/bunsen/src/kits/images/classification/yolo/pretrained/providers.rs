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
        data::{
            builds::GEOMETRY,
            pretrained::Prefabs,
        },
        kits::images::{
            classification::yolo::YoloClassifierContractConfig,
            support::card::{
                LABEL_NAMES,
                LABELS,
            },
        },
    };

    /// Every row is `ultralytics/{prefab}`: it states its prefab's geometry,
    /// binds `ImageNet`-1k's labels, and is the release file of its name,
    /// fp16, pinned, under the release's base, AGPL-3.0.
    #[test]
    fn test_every_row_is_a_pinned_release_file_of_its_prefab() {
        let factory = default_yolo_cls_factory().unwrap();
        let rows = factory.list();
        let names: Vec<String> = rows.iter().map(|(_, row)| row.name.to_string()).collect();
        assert_eq!(
            names,
            YoloClassifierContractConfig::prefab_names()
                .iter()
                .map(|p| format!("ultralytics/{p}"))
                .collect::<Vec<_>>()
        );
        for (_, row) in &rows {
            let name = &row.name;
            let prefab = name.segments()[1].as_str();
            let map = &row.resource_set();
            map.validate().unwrap();
            assert_eq!(map.keys(), [CHECKPOINT, LABEL_NAMES, LABELS], "{name}");
            assert_eq!(map.get(LABELS).unwrap().name, "imagenet/synsets-1k");
            assert_eq!(map.get(LABEL_NAMES).unwrap().name, "imagenet/lemmas");
            let geometry = &row.args.get(GEOMETRY).expect("a stated geometry").value;
            assert_eq!(
                *geometry,
                serde_json::to_value(YoloClassifierContractConfig::expect_prefab(prefab)).unwrap(),
                "{name}"
            );
            let checkpoint = map.get(CHECKPOINT).unwrap();
            assert_eq!(checkpoint.file, format!("{prefab}.pt"));
            assert_eq!(checkpoint.format.as_deref(), Some("pytorch fp16"));
            assert!(checkpoint.sha256.is_some(), "{name}: pinned");
            assert_eq!(row.license.as_deref(), Some("agpl-3.0"), "{name}");
        }
    }
}
