//! bunsen's Llama held in bf16 on CUDA, against `transformers`' bf16 decodes.
//!
//! `bf16::` holds the short greedy decodes of the 8B rows
//! (`testdata/lm_decoder/llama/transformers_bf16.json`), which a 24 GB device
//! holds only in bf16: Llama 3 8B Instruct (its rotary unscaled), Llama 3.1 8B
//! Instruct (NTK-by-parts at a factor of 8) and Llama Guard 3 8B. The prefill's
//! logits must be within twice `transformers`' own bf16 error from float32 (at
//! least 0.5) of its bf16 ones, and each step its token but a bf16 near-tie.
//!
//! The device is CUDA's, its default float f32; the weights load in bf16
//! under [`LoadPolicy::performance`]. A test binary of its own, so the f32
//! suites stay off CUDA. Needs `checkpoints`, `gpu-tests` and `cuda`.
#![cfg(all(feature = "checkpoints", feature = "gpu-tests", feature = "cuda"))]

use bunsen::data::formats::LoadPolicy;
use burn::prelude::*;
use generation_model_validation::{
    llama_bf16_rows,
    lm_decoder::llama::{
        bunsen_decode,
        load_construct_with,
        transformers_bf16_reference,
    },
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

    llama_bf16_rows!(check_row);
}
