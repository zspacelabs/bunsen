//! # YOLO semantic segmenter pretrained providers

use alloc::{
    sync::Arc,
    vec,
    vec::Vec,
};

use crate::data::builds::BuildProvider;

/// The YOLO semantic segmentation kit's name: its rows' `kit` tag.
pub const YOLO_SEM_KIT: &str = "yolo-sem";

/// The key of the checkpoint in a YOLO semantic segmenter's resource set.
pub use crate::data::builds::CHECKPOINT;

/// What the yolo-sem kit's loader implements, as a build catalog's contract:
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
    vec![Arc::new(
        crate::data::catalog::BuiltinCatalog::expect_provider(YOLO_SEM_CATALOG_CONTRACT),
    )]
}

/// The kit's factory: [`default_yolo_sem_providers`] behind
/// [`YoloSemanticSegmenterConstructConfig`](super::YoloSemanticSegmenterConstructConfig).
///
/// # Errors
/// As [`BuildFactory::register`](crate::data::builds::BuildFactory::register),
/// if two of the defaults share a name, which the tests pin they do not.
pub fn default_yolo_sem_factory() -> crate::errors::BunsenResult<
    crate::data::builds::BuildFactory<super::YoloSemanticSegmenterConstructConfig>,
> {
    crate::data::builds::BuildFactory::new().with_providers(default_yolo_sem_providers())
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
        kits::images::segmentation::yolo::YoloSemanticSegmenterContractConfig,
    };

    /// Every row is `ultralytics/{prefab}`: it states its prefab's geometry,
    /// and is the release file of its name, fp16, pinned, AGPL-3.0 (its
    /// class names are the file's own).
    #[test]
    fn test_every_row_is_a_pinned_release_file_of_its_prefab() {
        let factory = default_yolo_sem_factory().unwrap();
        let rows = factory.list();
        let names: Vec<String> = rows.iter().map(|(_, row)| row.name.to_string()).collect();
        assert_eq!(
            names,
            YoloSemanticSegmenterContractConfig::prefab_names()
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
                serde_json::to_value(YoloSemanticSegmenterContractConfig::expect_prefab(prefab))
                    .unwrap(),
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
