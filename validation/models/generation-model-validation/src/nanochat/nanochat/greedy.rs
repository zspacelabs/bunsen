//! bunsen's greedy decodes against upstream's, for every row, through every
//! [`KVCacheStorage`].

use bunsen::{
    ops::transformers::attention::testing::KV_CACHE_STORAGES,
    support::testing::{
        DeviceMemoryGuard,
        performance_device,
    },
};
use validation_support::lm::{
    NEAR_TIE,
    assert_greedy_steps,
};

use super::*;

/// bunsen, fed upstream's tokens, predicts each of them at every step but a
/// near-tie ([`NEAR_TIE`]), and its prefill's last logits are upstream's.
fn check_row(row: &str) {
    let device = performance_device();
    let _memory = DeviceMemoryGuard::new(&device);
    let fixture = upstream_reference();
    let record = &fixture[row];
    let bundle = load_construct(row, &device);

    for storage in KV_CACHE_STORAGES {
        let steps = bunsen_decode(
            &bundle,
            &record.prompt_ids,
            &record.ids[..record.ids.len() - 1],
            storage,
            &device,
        );
        let error = record.last_logits.assert_matches(
            &format!("{row} {storage:?} prefill logits"),
            steps[0].clone(),
            REFERENCE_LOGITS,
        );
        let ties = assert_greedy_steps(
            &format!("{row} {storage:?}"),
            "upstream",
            &record.ids,
            &record.margins,
            &steps,
            NEAR_TIE,
        );
        eprintln!(
            "{row} {storage:?}: prefill logits {error:?}; {} of {} tokens agree ({ties} near-ties): {:?}",
            steps.len() - ties,
            steps.len(),
            record.text
        );
    }
}

nanochat_d20_rows!(check_row);
nanochat_d18_rows!(check_row);
