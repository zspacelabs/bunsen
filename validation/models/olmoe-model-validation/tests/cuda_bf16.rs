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

use bunsen::{
    data::formats::LoadPolicy,
    ops::transformers::attention::testing::KV_CACHE_STORAGES,
    support::testing::NamedTolerance,
};
use burn::{
    prelude::*,
    tensor::DType,
};
use olmoe_model_validation::{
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
    fn olmoe_1b_7b_0924() {
        check_row("olmoe-1b-7b-0924");
    }

    #[test]
    #[serial_test::serial]
    fn olmoe_1b_7b_0125_instruct() {
        check_row("olmoe-1b-7b-0125-instruct");
    }
}
