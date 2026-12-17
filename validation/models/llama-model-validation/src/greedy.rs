//! bunsen's float32 greedy decodes against `transformers`', for every row,
//! through every [`KVCacheStorage`].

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
fn llama_3_2_1b() {
    check_row("llama-3.2-1b");
}

#[test]
#[serial_test::serial]
fn llama_3_2_1b_instruct() {
    check_row("llama-3.2-1b-instruct");
}

#[test]
#[serial_test::serial]
fn llama_3_2_3b_instruct() {
    check_row("llama-3.2-3b-instruct");
}

#[test]
#[serial_test::serial]
fn llama_guard_3_1b() {
    check_row("llama-guard-3-1b");
}

/// Llama 2 7B on the CPU: stored in f16, it loads in f32 (27 GB), past a
/// 24 GB device.
#[test]
#[serial_test::serial]
fn llama_2_7b_chat() {
    check_row("llama-2-7b-chat");
}
