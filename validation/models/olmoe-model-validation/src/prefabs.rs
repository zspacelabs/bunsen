//! Every row's checkpoint `config.json` against the kit's prefab.
//!
//! The configs are not committed: each is fetched from the row's repo at its
//! commit, pinned, and read through the kit's reader, whose geometry must be
//! the prefab's, the one every `OLMoE` row has.

use bunsen::{
    data::{
        builds::CONFIG,
        pretrained::Prefabs,
        resources::ResourceSet,
    },
    kits::language::generation::olmo::{
        OlmoeContractConfig,
        interop::transformers::olmoe_config_from_path,
        pretrained::default_olmoe_factory,
    },
};

use super::*;

#[test]
fn test_every_row_is_the_prefab() {
    let factory = default_olmoe_factory().expect("the OLMoE factory");
    let cache = weights_cache();
    let ids = factory.ids();
    assert_eq!(ids.len(), 6);
    let prefab = format!("{:?}", OlmoeContractConfig::expect_prefab("olmoe-1b-7b"));
    for id in ids {
        let (_, row) = factory.lookup(&id).unwrap();
        let mut map = ResourceSet::new(row.resource_set().name.clone());
        map.insert(row.resource_set().try_get(CONFIG).unwrap().clone());
        let loaded = cache.load(&map).unwrap_or_else(|e| panic!("{id}: {e}"));
        let config = olmoe_config_from_path(loaded.expect(CONFIG).unwrap())
            .unwrap_or_else(|e| panic!("{id}: {e}"));
        assert_eq!(format!("{config:?}"), prefab, "{id}: the prefab's geometry");
    }
}
