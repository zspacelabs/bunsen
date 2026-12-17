//! bunsen's Qwen3.5 held in bf16 on CUDA, against `transformers`' bf16
//! decodes: the short decode of `qwen3.5-9b`, its prefill's logits within
//! twice `transformers`' own bf16 error from f32, and every token but a bf16
//! near-tie.
//!
//! The device is CUDA's, its default float f32; the weights load in bf16
//! under [`LoadPolicy::performance`]. A test binary of its own, so the f32
//! suites stay off CUDA. Needs `checkpoints`, `gpu-tests` and `cuda`.
#![cfg(all(feature = "checkpoints", feature = "gpu-tests", feature = "cuda"))]

use bunsen::data::formats::LoadPolicy;
use burn::prelude::*;
use generation_model_validation::{
    lm_decoder::qwen3_5::{
        bunsen_decode,
        load_construct_with,
        transformers_bf16_reference,
    },
    qwen3_5_bf16_rows,
};
use validation_support::lm::assert_bf16_row;

fn check_row(row: &str) {
    let device = Device::cuda(0);
    let fixture = transformers_bf16_reference();
    let record = &fixture[row];
    let bundle = load_construct_with(row, &device, LoadPolicy::performance());
    assert_bf16_row(
        row,
        record,
        bundle.model.embedding.weight.dtype(),
        |storage| {
            bunsen_decode(
                &bundle,
                &record.prompt_ids,
                &record.ids[..record.ids.len() - 1],
                storage,
                &device,
            )
        },
    );
}

mod bf16 {
    use super::*;

    qwen3_5_bf16_rows!(check_row);
}
