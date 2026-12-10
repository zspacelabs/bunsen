//! The rows too large for a device in float32, on the CPU.
//!
//! [`SMOKE_ROWS`]' checkpoints (Llama 2 13B: 52 GB in float32) fit no 24 GB
//! device, and are stored in f16, which bunsen widens rather than narrowing
//! to bf16; so `models.yml` pins them to `flex`: a build without a backend
//! feature, whose performance device is the CPU. A `load` check maps the
//! whole checkpoint onto the module; a `smoke` check decodes a few tokens.

use bunsen::{
    blocks::transformers::models::language_decoder::LmDecoderMeta,
    support::testing::performance_device,
};

use super::*;

/// The whole checkpoint of `row`, loaded: every parameter applied (a
/// missing tensor fails the load), in f32, and the model the row's geometry.
fn check_load(row: &str) {
    let device = performance_device();
    let bundle = load_construct(row, &device);
    let model = &bundle.model;
    eprintln!(
        "{row}: loaded, {} layers, {} tokens",
        model.n_layers(),
        model.n_vocab()
    );
    assert_eq!(model.n_layers(), 40, "{row}");
    assert_eq!(model.n_vocab(), 32_000, "{row}");
    assert_eq!(
        model.embedding.weight.dtype(),
        burn::tensor::DType::F32,
        "{row}"
    );
}

/// bunsen's greedy decode of `row` from `transformers`' prompt, through the
/// default KV cache: each step `transformers`' token but a near-tie
/// ([`NEAR_TIE`]), and the prefill's last logits `transformers`'.
fn check_smoke(row: &str) {
    let device = performance_device();
    let record = &transformers_smoke_reference()[row];
    let bundle = load_construct(row, &device);
    let steps = bunsen_decode(
        &bundle,
        &record.prompt_ids,
        &record.ids[..record.ids.len() - 1],
        KVCacheStorage::Auto,
        &device,
    );
    check_decode(row, record, &steps, TRANSFORMERS_LOGITS, NEAR_TIE);
}

mod load {
    use super::*;

    #[test]
    fn llama_2_13b_chat() {
        check_load("llama-2-13b-chat");
    }
}

mod smoke {
    use super::*;

    #[test]
    fn llama_2_13b_chat() {
        check_smoke("llama-2-13b-chat");
    }
}
