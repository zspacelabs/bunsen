//! bunsen's Llama held in bf16 on CUDA, against `transformers`' bf16 decodes.
//!
//! `bf16::` holds the short greedy decodes of the 8B rows
//! (`testdata/transformers_bf16.json`), which a 24 GB device holds only in
//! bf16: Llama 3 8B Instruct (its rotary unscaled), Llama 3.1 8B Instruct
//! (NTK-by-parts at a factor of 8) and Llama Guard 3 8B. The prefill's logits
//! must be within twice `transformers`' own bf16 error from float32 (at
//! least 0.5) of its bf16 ones, and each step its token but a bf16 near-tie.
//!
//! The device is CUDA's, its default float f32; the weights load in bf16
//! under [`LoadPolicy::performance`]. A test binary of its own, so the f32
//! suites stay off CUDA. Needs `checkpoints`, `gpu-tests` and `cuda`.
#![cfg(all(feature = "checkpoints", feature = "gpu-tests", feature = "cuda"))]

use bunsen::{
    data::formats::LoadPolicy,
    ops::transformers::attention::KVCacheStorage,
};
use burn::{
    prelude::*,
    tensor::DType,
};
use llama_model_validation::{
    bf16_rows,
    bunsen_decode,
    load_construct_with,
    load_vision_construct,
    transformers_bf16_reference,
    transformers_vision_reference,
    vision_decode,
    vision_rows,
};
use validation_support::lm::{
    BF16_NEAR_TIE,
    assert_bf16_row,
    assert_decode,
    bf16_logits_tolerance,
};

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

    bf16_rows!(check_row);
}

/// The bf16 decode of a Vision row: its image processed by bunsen, and
/// `transformers`' prompt decoded through the KV cache, within twice its own
/// bf16 error (at least 0.5).
fn check_vision_row(row: &str) {
    let device = Device::cuda(0);
    let fixture = transformers_vision_reference();
    let record = &fixture[row];
    let own = record
        .bf16
        .f32_last_logits_max_abs
        .expect("bf16's own error");
    let bundle = load_vision_construct(row, &device, LoadPolicy::performance());
    assert_eq!(
        bundle.model.language_model.float_dtype(),
        DType::BF16,
        "{row}: performance() keeps bf16 where CUDA accelerates it"
    );
    let steps = vision_decode(
        &bundle,
        record,
        &record.bf16.ids[..record.bf16.ids.len() - 1],
        KVCacheStorage::Auto,
        &device,
    );
    assert_decode(
        &format!("{row} bf16 (transformers' own bf16 error {own:.3})"),
        &record.bf16,
        &steps,
        bf16_logits_tolerance(own),
        BF16_NEAR_TIE,
    );
}

mod vision_bf16 {
    use super::*;

    vision_rows!(check_vision_row);
}
