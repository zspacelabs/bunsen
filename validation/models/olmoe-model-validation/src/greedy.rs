//! bunsen's float32 greedy decode of the 0125 base, float32 on disk, against
//! `transformers`', through every [`KVCacheStorage`]: the whole model, on
//! the backend the validation schedule pins it to (the CPU, `flex`: 27.7 GB
//! of float32 weights, past a card).

use bunsen::{
    ops::transformers::attention::testing::KV_CACHE_STORAGES,
    support::testing::{
        DeviceMemoryGuard,
        performance_device,
    },
};

use super::*;

/// bunsen, fed `transformers`' tokens, predicts each of them at every step
/// but a near-tie ([`NEAR_TIE`]), and its prefill's last logits are
/// `transformers`'.
fn check_row(row: &str) {
    let device = performance_device();
    let _memory = DeviceMemoryGuard::new(&device);
    let fixture = transformers_reference();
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
        check_decode(
            &format!("{row} {storage:?}"),
            record,
            &steps,
            TRANSFORMERS_LOGITS,
            NEAR_TIE,
        );
    }
}

#[test]
#[serial_test::serial]
fn olmoe_1b_7b_0125() {
    check_row("olmoe-1b-7b-0125");
}
