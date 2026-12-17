//! bunsen's Llama 3.2 Vision held in bf16 on CUDA, against `transformers`'
//! bf16 decode.
//!
//! `vision_bf16::` holds the decode of each Vision row
//! (`testdata/mllama/mllama/transformers_vision.json`): its image processed
//! by bunsen, and `transformers`' prompt decoded through the KV cache, its
//! prefill's logits within twice `transformers`' own bf16 error from float32
//! (at least 0.5) of its bf16 ones, and each step its token but a bf16
//! near-tie.
//!
//! The device is CUDA's, its default float f32; the weights load in bf16
//! under [`LoadPolicy::performance`]. Needs `checkpoints`, `gpu-tests` and
//! `cuda`.
#![cfg(all(feature = "checkpoints", feature = "gpu-tests", feature = "cuda"))]

use bunsen::{
    data::formats::LoadPolicy,
    ops::transformers::attention::KVCacheStorage,
};
use burn::{
    prelude::*,
    tensor::DType,
};
use generation_model_validation::{
    mllama::mllama::{
        load_vision_construct,
        transformers_vision_reference,
        vision_decode,
    },
    mllama_vision_rows,
};
use validation_support::lm::{
    BF16_NEAR_TIE,
    assert_decode,
    bf16_logits_tolerance,
};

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

    mllama_vision_rows!(check_vision_row);
}
