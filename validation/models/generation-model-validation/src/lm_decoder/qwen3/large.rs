//! The mixtures of experts too large for a device, on the CPU in float32.
//!
//! [`SMOKE_ROWS`]' checkpoints (122 GB in float32 for `Qwen3-30B-A3B`) fit
//! no 24 GB device, so `models.yml` pins them to `flex`: a build without a
//! backend feature, whose performance device is the CPU. A `load` check maps
//! the whole checkpoint onto the module, its experts stored one tensor per
//! expert and stacked at load; a `smoke` check decodes a few tokens.

use bunsen::{
    blocks::transformers::models::language_decoder::LmDecoderMeta,
    support::testing::performance_device,
};
use validation_support::lm::{
    NEAR_TIE,
    assert_decode,
};

use super::*;

/// The whole checkpoint of `row`, loaded: every parameter applied (a
/// missing tensor fails the load), and the model the row's geometry, its
/// layers mixtures of experts.
fn check_load(row: &str) {
    let device = performance_device();
    let bundle = load_construct(row, &device);
    let model = &bundle.model;
    let config =
        bunsen::kits::language::generation::attention_lm::pretrained::default_qwen3_factory()
            .lookup(row)
            .unwrap();
    eprintln!("{row}: loaded {}", config.1.name);
    assert_eq!(model.n_layers(), 48, "{row}");
    assert_eq!(model.n_vocab(), N_VOCAB, "{row}");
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
    assert_decode(row, record, &steps, TRANSFORMERS_LOGITS, NEAR_TIE);
}

mod load {
    use super::*;

    smoke_rows!(check_load);
}

mod smoke {
    use super::*;

    smoke_rows!(check_smoke);
}
