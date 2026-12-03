//! Each row's checkpoint `config.json` against the kit's prefabs, and each
//! validated revision's.
//!
//! The configs are not committed: each is fetched from the row's repo at its
//! commit, pinned (a revision's from the Hub's listing at its branch's
//! commit), and read through the kit's reader, whose geometry must be one of
//! the prefabs', and a revision's its row's.

use bunsen::{
    data::{
        builds::CONFIG,
        pretrained::Prefabs,
        resources::ResourceSet,
    },
    kits::language::generation::olmo::{
        OlmicroContractConfig,
        interop::transformers::olmicro_config_from_path,
        pretrained::default_olmicro_factory,
    },
};

use super::*;

/// `row`'s geometry, from its `config.json`.
fn geometry(row: &str) -> String {
    let factory = default_olmicro_factory().expect("the olmo factory");
    let cache = weights_cache();
    let resolved = factory
        .resolve(row, &cache)
        .unwrap_or_else(|e| panic!("{row}: {e}"));
    let set = resolved.model.to_resource_set();
    let mut map = ResourceSet::new(set.name.clone());
    map.insert(set.try_get(CONFIG).unwrap().clone());
    let loaded = cache.load(&map).unwrap_or_else(|e| panic!("{row}: {e}"));
    let config = olmicro_config_from_path(loaded.expect(CONFIG).unwrap())
        .unwrap_or_else(|e| panic!("{row}: {e}"));
    format!("{config:?}")
}

#[test]
fn test_every_row_is_a_prefab() {
    let factory = default_olmicro_factory().expect("the olmo factory");
    assert_eq!(factory.ids().len(), 5);
    for row in ROWS {
        let config = geometry(row);
        assert!(
            OlmicroContractConfig::PREFABS
                .iter()
                .any(|(_, prefab)| format!("{:?}", prefab()) == config),
            "{row}: no prefab is its geometry"
        );
        if let Some((base, _)) = row.split_once('@') {
            assert_eq!(config, geometry(base), "{row}: its row's geometry");
        }
    }
}
