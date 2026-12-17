//! Every row's checkpoint `config.json`: one geometry.
//!
//! The configs are not committed: each is fetched from the row's repo at its
//! commit, pinned, and read through the kit's reader: every `OLMoE` row has
//! one geometry.

use bunsen::{
    data::builds::CONFIG,
    kits::language::generation::olmo::{
        interop::transformers::olmoe_config_from_path,
        pretrained::default_olmoe_factory,
    },
};
use validation_support::fetch_subset;

use super::*;

#[test]
fn test_every_row_has_one_geometry() {
    let factory = default_olmoe_factory();
    let cache = weights_cache();
    let ids = factory.ids();
    assert_eq!(ids.len(), 6);
    let mut first: Option<(String, String)> = None;
    for id in ids {
        let (_, row) = factory.lookup(&id).unwrap();
        let loaded = fetch_subset(&cache, &row.resource_set(), &[CONFIG]);
        let config = olmoe_config_from_path(loaded.try_path(CONFIG).unwrap())
            .unwrap_or_else(|e| panic!("{id}: {e}"));
        let config = format!("{config:?}");
        match &first {
            Some((first_id, geometry)) => {
                assert_eq!(&config, geometry, "{id}: {first_id}'s geometry");
            }
            None => first = Some((id.clone(), config)),
        }
    }
}
