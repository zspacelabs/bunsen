//! # YOLO detector pretrained providers

use alloc::{
    sync::Arc,
    vec,
    vec::Vec,
};

use crate::data::builds::BuildProvider;

/// The YOLO detection kit's name: its rows' `kit` tag.
pub const YOLO_DET_KIT: &str = "yolo";

/// The key of the checkpoint in a YOLO detector's resource set.
pub use crate::data::builds::CHECKPOINT;

/// What the yolo kit's loader implements, as a build catalog's contract:
/// `contract.yml`, gathered by
/// [`kit_catalog_contracts`](crate::kits::support::pretrained::catalog_contracts::kit_catalog_contracts).
pub const YOLO_DET_CONTRACT: &str = include_str!("contract.yml");

/// The contract the kit's loader implements, by its name in the built-in
/// catalog's `$contracts`: the kit's `catalog:` rows are its builds.
pub const YOLO_DET_CATALOG_CONTRACT: &str = "yolo-detector";

/// The detector a caller loads when it names none.
pub const DEFAULT_YOLO_DET_MODEL: &str = "ultralytics/yolov8n";

/// The kit's compiled-in providers: the catalog provider of its rows
/// (`ultralytics/yolov8n`), each a release file in the geometry it states.
pub fn default_yolo_det_providers() -> Vec<Arc<dyn BuildProvider>> {
    vec![Arc::new(
        crate::data::catalog::ProcessCatalog::expect_provider(YOLO_DET_CATALOG_CONTRACT),
    )]
}

/// The kit's factory: [`default_yolo_det_providers`] behind
/// [`YoloDetectorConstructConfig`](super::YoloDetectorConstructConfig).
///
/// # Errors
/// As [`BuildFactory::register`](crate::data::builds::BuildFactory::register),
/// if two of the defaults share a name, which the tests pin they do not.
pub fn default_yolo_det_factory() -> crate::errors::BunsenResult<
    crate::data::builds::BuildFactory<super::YoloDetectorConstructConfig>,
> {
    crate::data::builds::BuildFactory::new().with_providers(default_yolo_det_providers())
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
        kits::images::detection::yolo::YoloDetectorContractConfig,
    };

    /// `value` with every object's `null` fields removed, as the catalog
    /// writes an optional field it does not set.
    fn without_nulls(value: serde_json::Value) -> serde_json::Value {
        match value {
            serde_json::Value::Object(map) => map
                .into_iter()
                .filter(|(_, v)| !v.is_null())
                .map(|(k, v)| (k, without_nulls(v)))
                .collect(),
            other => other,
        }
    }

    /// Every row is `ultralytics/{prefab}`: it states its prefab's geometry
    /// (its unset optional fields absent), and is the release file of its
    /// name, fp16, pinned, AGPL-3.0 (its class names are the file's own).
    #[test]
    fn test_every_row_is_a_pinned_release_file_of_its_prefab() {
        let factory = default_yolo_det_factory().unwrap();
        let rows = factory.list();
        let names: Vec<String> = rows.iter().map(|(_, row)| row.name.to_string()).collect();
        assert_eq!(
            names,
            YoloDetectorContractConfig::prefab_names()
                .iter()
                .map(|p| format!("ultralytics/{p}"))
                .collect::<Vec<_>>()
        );
        for (_, row) in &rows {
            let name = &row.name;
            let prefab = name.segments()[1].as_str();
            let map = &row.resource_set();
            map.validate().unwrap();
            assert_eq!(map.keys(), [CHECKPOINT], "{name}");
            let geometry = &row.args.get(GEOMETRY).expect("a stated geometry").value;
            assert_eq!(
                *geometry,
                without_nulls(
                    serde_json::to_value(YoloDetectorContractConfig::expect_prefab(prefab))
                        .unwrap()
                ),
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
