//! bunsen's float32 greedy decodes against `transformers`', for every row,
//! through every [`KVCacheStorage`].

use bunsen::{
    ops::transformers::attention::testing::KV_CACHE_STORAGES,
    support::testing::{
        DeviceMemoryGuard,
        performance_device,
    },
};
use validation_support::lm::{
    NEAR_TIE,
    assert_decode,
};

use super::*;

/// bunsen, fed `transformers`' tokens, predicts each of them at every step
/// but a near-tie ([`NEAR_TIE`]), and its prefill's last logits are
/// `transformers`'.
pub(crate) fn check_row_against(
    row: &str,
    fixture: &BTreeMap<String, GreedyRecord>,
) {
    let device = performance_device();
    let _memory = DeviceMemoryGuard::new(&device);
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
        assert_decode(
            &format!("{row} {storage:?}"),
            record,
            &steps,
            TRANSFORMERS_LOGITS,
            NEAR_TIE,
        );
    }
}

fn check_row(row: &str) {
    check_row_against(row, &transformers_reference());
}

olmicro_rows!(check_row);
