//! The mixtures of experts too large for this machine's memory, checked
//! from their checkpoints' headers alone (`header::`): each shard's header
//! read by a range request, nothing fetched past it, and the tensors it
//! describes held to the model the row's `config.json` builds, on the CPU,
//! its parameters never allocated.

use bunsen::{
    kits::{
        language::generation::qwen3::pretrained::{
            Qwen3ConstructConfig,
            default_qwen3_factory,
        },
        support::pretrained::check_header,
    },
    support::testing::cpu_device,
};

use super::*;

/// `row`'s checkpoint, from its shards' headers, held to its model as the
/// kit's loader would load it: every parameter loaded, every shape right;
/// no tensor left unused.
fn check_row_header(row: &str) {
    let cache = weights_cache();
    let map = default_qwen3_factory()
        .expect("the factory")
        .resolve(row, &cache)
        .unwrap_or_else(|e| panic!("{row}: {e}"))
        .model
        .to_resource_set();
    let checked = check_header::<Qwen3ConstructConfig>(&map, &cache, &cpu_device())
        .unwrap_or_else(|e| panic!("{row}: {e:#}"));
    eprintln!(
        "{row}: {} parameters checked, {} tensors unused",
        checked.applied.len(),
        checked.unused.len()
    );
    assert!(checked.unused.is_empty(), "{row}: {:?}", checked.unused);
}

mod header {
    use super::*;

    #[test]
    fn qwen3_235b_a22b() {
        check_row_header("qwen3-235b-a22b");
    }

    #[test]
    fn qwen3_coder_480b_a35b_instruct() {
        check_row_header("qwen3-coder-480b-a35b-instruct");
    }
}
