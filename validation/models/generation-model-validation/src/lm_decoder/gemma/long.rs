//! bunsen's float32 decodes at the end of a long multi-turn conversation
//! (`testdata/lm_decoder/gemma/transformers_long.json`) against
//! `transformers`', for each of [`LONG_F32_ROWS`], through every
//! [`KVCacheStorage`].
//!
//! The prompt is long enough (2048 positions or more) for rounding to build
//! up over the context, and its last question asks about a ledger line far
//! back, past `gemma-3-1b-it`'s 512-position window. bunsen in float32 must
//! decode as `transformers` does in float32; the bf16 runs
//! (`tests/cuda_bf16/lm_decoder/gemma.rs`, `long_bf16::`) are measured against
//! the same fixture.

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

/// bunsen, fed `transformers`' float32 tokens after the long prompt,
/// predicts each of them at every step but a near-tie ([`NEAR_TIE`]), and
/// its prefill's last logits are `transformers`'.
fn check_row(row: &str) {
    let device = performance_device();
    let _memory = DeviceMemoryGuard::new(&device);
    let fixture = transformers_long_reference();
    let record = &fixture.rows[row];
    let reference = &record.f32;
    let bundle = load_construct(row, &device);

    for storage in KV_CACHE_STORAGES {
        let (steps, _) = bunsen_decode(
            &bundle,
            &record.prompt_ids,
            &reference.ids[..reference.ids.len() - 1],
            storage,
            &device,
        );
        let error = reference.last_logits.assert_matches(
            &format!("{row} {storage:?} long prefill logits"),
            steps[0].clone(),
            TRANSFORMERS_LOGITS,
        );
        let ties = assert_greedy_steps(
            &format!("{row} {storage:?}"),
            "transformers",
            &reference.ids,
            &reference.margins,
            &steps,
            NEAR_TIE,
        );
        eprintln!(
            "{row} {storage:?} long ({} positions): prefill logits {error:?}; {} of {} tokens agree ({ties} near-ties): {:?}",
            record.prompt_ids.len(),
            steps.len() - ties,
            steps.len(),
            reference.text
        );
    }
}

long_f32_rows!(check_row);
