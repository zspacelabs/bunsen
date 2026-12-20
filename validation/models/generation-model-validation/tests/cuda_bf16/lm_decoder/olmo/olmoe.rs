//! bunsen's `OLMoE` held in bf16 on CUDA, against `transformers`' bf16
//! decodes, the checkpoints' stored dtype: the whole model on one card (13.8
//! GB), its prefill's logits within twice `transformers`' own bf16 error from
//! f32, and every token but a bf16 near-tie. The only whole mixture of
//! experts on a card: the experts' dispatch on real bucket sizes, the
//! decode's gather of 8 of 64 experts, and bf16 routing.
//!
//! The device is CUDA's, its default float f32; the weights load in bf16
//! under [`LoadPolicy::performance`]. A test binary of its own, so the f32
//! suites stay off CUDA. Needs `checkpoints`, `gpu-tests` and `cuda`.
#![cfg(all(feature = "checkpoints", feature = "gpu-tests", feature = "cuda"))]

use bunsen::data::formats::LoadPolicy;
use burn::prelude::*;
use generation_model_validation::{
    lm_decoder::olmo::olmoe::{
        bunsen_decode,
        load_construct_with,
        transformers_bf16_reference,
    },
    olmoe_bf16_rows,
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

    olmoe_bf16_rows!(check_row);
}
