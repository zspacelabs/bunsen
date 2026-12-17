//! Each row's checkpoint `config.json`, read.
//!
//! The configs are not committed (`[decided_gating]`): each is fetched from
//! the row's mirror, pinned, and read through the kit's reader, unsloth's
//! edits to the configs and all.

use bunsen::{
    data::{
        builds::CONFIG,
        resources::ResourceSet,
    },
    kits::language::generation::gemma::{
        interop::transformers::gemma_config_from_path,
        pretrained::default_gemma_factory,
    },
};

use super::*;

#[test]
fn test_every_rows_config_reads() {
    let factory = default_gemma_factory().expect("the gemma factory");
    let cache = weights_cache();
    let ids = factory.ids();
    assert_eq!(ids.len(), 14);
    for id in ids {
        let (_, row) = factory.lookup(&id).unwrap();
        let mut map = ResourceSet::new(row.resource_set().name.clone());
        map.insert(row.resource_set().try_get(CONFIG).unwrap().clone());
        let loaded = cache.load(&map).unwrap_or_else(|e| panic!("{id}: {e}"));
        gemma_config_from_path(loaded.try_path(CONFIG).unwrap())
            .unwrap_or_else(|e| panic!("{id}: {e}"));
    }
}
