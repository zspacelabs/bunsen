//! A row's checkpoint held to its kit's model from the shards' headers alone.

use bunsen::{
    kits::support::pretrained::{
        TransformersLmKit,
        check_header,
        default_lm_factory,
    },
    support::testing::cpu_device,
};

use crate::weights_cache;

/// `row`'s checkpoint, from its shards' headers, held to the kit `K`'s model
/// as its loader would load it ([`check_header`]): every parameter loaded,
/// every shape right, on the CPU, the parameters never allocated; a tensor
/// left unused only under one of `unused_prefixes` (none, for a checkpoint
/// the model reads whole). Each shard's header is read by a range request,
/// and nothing past it is fetched. Reports the counts on stderr.
///
/// # Panics
/// When the row does not resolve through `K`'s factory
/// ([`default_lm_factory`]), [`check_header`] fails, or a tensor is left
/// unused outside `unused_prefixes`.
#[track_caller]
pub fn assert_row_header<K: TransformersLmKit>(
    row: &str,
    unused_prefixes: &[&str],
) {
    let cache = weights_cache();
    let map = default_lm_factory::<K>()
        .resolve(row, &cache)
        .unwrap_or_else(|e| panic!("{row}: {e}"))
        .model
        .to_resource_set();
    let checked =
        check_header::<K>(&map, &cache, &cpu_device()).unwrap_or_else(|e| panic!("{row}: {e:#}"));
    eprintln!(
        "{row}: {} parameters checked, {} tensors unused",
        checked.applied.len(),
        checked.unused.len()
    );
    assert!(
        checked
            .unused
            .iter()
            .all(|u| unused_prefixes.iter().any(|p| u.starts_with(p))),
        "{row}: {:?}",
        checked.unused
    );
}
