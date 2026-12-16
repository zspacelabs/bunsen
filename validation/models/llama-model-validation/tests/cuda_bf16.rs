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
    ops::transformers::attention::testing::KV_CACHE_STORAGES,
    support::testing::NamedTolerance,
};
use burn::{
    prelude::*,
    tensor::DType,
};
use llama_model_validation::{
    BF16_NEAR_TIE,
    bunsen_decode,
    check_decode,
    load_construct_with,
    transformers_bf16_reference,
};

fn check_row(row: &str) {
    let device = Device::cuda(0);
    let fixture = transformers_bf16_reference();
    let record = &fixture[row];
    let own = record.f32_last_logits_max_abs.expect("bf16's own error");
    let bundle = load_construct_with(row, &device, LoadPolicy::performance());
    assert_eq!(
        bundle.model.embedding.weight.dtype(),
        DType::BF16,
        "{row}: performance() keeps bf16 where CUDA accelerates it"
    );
    for storage in KV_CACHE_STORAGES {
        let steps = bunsen_decode(
            &bundle,
            &record.prompt_ids,
            &record.ids[..record.ids.len() - 1],
            storage,
            &device,
        );
        assert_eq!(
            steps[0].dtype(),
            DType::F32,
            "{row}: the logits leave in f32"
        );
        check_decode(
            &format!("{row} {storage:?} bf16 (transformers' own bf16 error {own:.3})"),
            record,
            &steps,
            NamedTolerance::new("bf16 logits", 5e-2, (2.0 * own).max(0.5)),
            BF16_NEAR_TIE,
        );
    }
}

mod bf16 {
    use super::*;

    #[test]
    #[serial_test::serial]
    fn llama_3_8b_instruct() {
        check_row("llama-3-8b-instruct");
    }

    #[test]
    #[serial_test::serial]
    fn llama_3_1_8b_instruct() {
        check_row("llama-3.1-8b-instruct");
    }

    #[test]
    #[serial_test::serial]
    fn llama_guard_3_8b() {
        check_row("llama-guard-3-8b");
    }
}

/// The bf16 decode of a Vision row: its image processed by bunsen, and
/// `transformers`' prompt decoded through the KV cache, within twice its own
/// bf16 error (at least 0.5).
fn check_vision_row(row: &str) {
    use llama_model_validation::{
        load_vision_construct,
        transformers_vision_reference,
        vision_decode,
    };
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
        bunsen::ops::transformers::attention::KVCacheStorage::Auto,
        &device,
    );
    check_decode(
        &format!("{row} bf16 (transformers' own bf16 error {own:.3})"),
        &record.bf16,
        &steps,
        NamedTolerance::new("bf16 logits", 5e-2, (2.0 * own).max(0.5)),
        BF16_NEAR_TIE,
    );
}

mod vision_bf16 {
    use super::*;

    #[test]
    #[serial_test::serial]
    fn llama_3_2_11b_vision_instruct() {
        check_vision_row("llama-3.2-11b-vision-instruct");
    }
}
