//! Llama 3.2 Vision in float32, on the CPU, run by name.
//!
//! The 11B Vision Instruct checkpoint is 43 GB in float32, past a 24 GB
//! device; `models.yml` checks its row in bf16 on cuda (`vision_bf16::`, in
//! the `cuda_bf16` test binary), and a row is checked on one backend, so this
//! float32 check is not scheduled: it is ignored, and run by name (on the CPU
//! whatever the build's backend; about 8 minutes on 64 cores):
//!
//! ```sh
//! cd validation && cargo test -p generation-model-validation \
//!     --features checkpoints,gpu-tests --lib -- --ignored mllama::mllama::vision::
//! ```
//!
//! The check loads the whole checkpoint (every parameter applied, in f32),
//! holds bunsen's processor to `transformers`' (the image within the
//! resampling's rounding, the resized image exactly), and decodes from
//! `transformers`' prompt and pixels: the prefill's last logits
//! `transformers`', and each step its token but a near-tie ([`NEAR_TIE`]).
use bunsen::{
    blocks::transformers::models::language_decoder::LmDecoderMeta,
    support::testing::cpu_device,
};
use burn::tensor::FloatDType;
use validation_support::lm::{
    NEAR_TIE,
    assert_decode,
};

use super::*;
use crate::lm_decoder::llama::TRANSFORMERS_LOGITS;

/// The f32 load and greedy decode of `row` against `transformers`.
fn check_row(row: &str) {
    let device = cpu_device();
    let fixture = transformers_vision_reference();
    let record = &fixture[row];
    let bundle = load_vision_construct(row, &device, LoadPolicy::min_precision(FloatDType::F32));
    let model = &bundle.model;
    assert_eq!(model.language_model.n_layers(), 40, "{row}");
    assert_eq!(
        model.language_model.float_dtype(),
        burn::tensor::DType::F32,
        "{row}"
    );
    let steps = vision_decode(
        &bundle,
        record,
        &record.f32.ids[..record.f32.ids.len() - 1],
        KVCacheStorage::Auto,
        &device,
    );
    assert_decode(row, &record.f32, &steps, TRANSFORMERS_LOGITS, NEAR_TIE);
}

mod vision {
    use super::*;

    mllama_vision_rows!(
        #[ignore = "43 GB in float32, on the CPU: models.yml checks the row in bf16 on cuda; run by name"]
        check_row
    );
}
