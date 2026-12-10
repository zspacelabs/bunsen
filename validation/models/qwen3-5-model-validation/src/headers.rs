//! The mixtures of experts too large for this machine's memory, checked
//! from their checkpoints' headers alone (`header::`): each shard's header
//! read by a range request, nothing fetched past it, and the tensors it
//! describes held to the model the row's `config.json` builds, on the CPU,
//! its parameters never allocated.

use bunsen::{
    kits::{
        language::generation::qwen3_5::pretrained::{
            Qwen3_5ConstructConfig,
            default_qwen3_5_factory,
        },
        support::pretrained::check_header,
    },
    support::testing::cpu_device,
};

use super::*;

/// `row`'s checkpoint, from its shards' headers, held to its model as the
/// kit's loader would load it: every parameter loaded, every shape right;
/// unused, the vision tower's tensors and the multi-token prediction head's
/// alone (the text model has neither).
fn check_row_header(row: &str) {
    let cache = weights_cache();
    let map = default_qwen3_5_factory()
        .expect("the factory")
        .resolve(row, &cache)
        .unwrap_or_else(|e| panic!("{row}: {e}"))
        .model
        .to_resource_set();
    let checked = check_header::<Qwen3_5ConstructConfig>(&map, &cache, &cpu_device())
        .unwrap_or_else(|e| panic!("{row}: {e:#}"));
    eprintln!(
        "{row}: {} parameters checked, {} tensors unused",
        checked.applied.len(),
        checked.unused.len()
    );
    assert!(
        checked
            .unused
            .iter()
            .all(|u| u.starts_with("model.visual.") || u.starts_with("mtp.")),
        "{row}: {:?}",
        checked.unused
    );
}

mod header {
    use super::*;

    #[test]
    fn qwen3_5_122b_a10b() {
        check_row_header("qwen3.5-122b-a10b");
    }

    #[test]
    fn qwen3_5_397b_a17b() {
        check_row_header("qwen3.5-397b-a17b");
    }
}
