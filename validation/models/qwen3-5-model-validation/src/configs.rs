//! Each row's checkpoint `config.json`, read.
//!
//! The configs are not committed: each is fetched from the row's repo,
//! pinned, and read through the kit's reader.

use bunsen::{
    data::{
        builds::CONFIG,
        resources::ResourceSet,
    },
    kits::language::generation::qwen3_5::{
        interop::transformers::qwen3_5_config_from_path,
        pretrained::default_qwen3_5_factory,
    },
};

use super::*;

#[test]
fn test_every_rows_config_reads() {
    let factory = default_qwen3_5_factory().expect("the qwen3.5 factory");
    let cache = weights_cache();
    let ids = factory.ids();
    assert_eq!(ids.len(), 13);
    for id in ids {
        let (_, row) = factory.lookup(&id).unwrap();
        let mut map = ResourceSet::new(row.resource_set().name.clone());
        map.insert(row.resource_set().try_get(CONFIG).unwrap().clone());
        let loaded = cache.load(&map).unwrap_or_else(|e| panic!("{id}: {e}"));
        qwen3_5_config_from_path(loaded.try_path(CONFIG).unwrap())
            .unwrap_or_else(|e| panic!("{id}: {e}"));
    }
}
