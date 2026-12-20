//! # Llama 3.2 Vision cross-check against `transformers`.
//!
//! Validates [`bunsen`]'s Llama 3.2 Vision
//! (`kits::language::generation::mllama`), `llama-3.2-11b-vision-instruct`,
//! against `transformers`' own greedy decodes from an image and a question: in
//! bf16 on cuda (`vision_bf16::`, in the `cuda_bf16` test binary), and in
//! float32 on the CPU by a check run by name (`vision::`, 43 GB). Both feed the
//! model `transformers`' own pixels (its resized image, which bunsen's
//! processor turns into them exactly) and hold bunsen's processing of the
//! original image to `transformers`' within the resampling's rounding, since 40
//! vision layers carry a pixel's rounding into the logits. The decodes run
//! bunsen through its [`KVCache`](bunsen::ops::transformers::attention::KVCache).
//!
//! ## This family hosts nothing
//!
//! The checkpoint comes through bunsen's own pinned row, from Meta's gated
//! `meta-llama/` repo, fetched at run time into the weights cache by the tests
//! that read it (feature **`checkpoints`**). The fixture is ids, texts, pixels
//! and logits (`validation/tools/gen_mllama_fixtures.py` writes it):
//!
//! - `testdata/mllama/mllama/transformers_vision.json`: the float32 and bf16
//!   greedy decodes of [`VISION_ROWS`] from an image and a question, and the
//!   processor's pixels; with the resized image beside it,
//!   `testdata/mllama/mllama/banana.ROW.png`.
//!
//! The fixture's integrity is checked with Llama's
//! ([`lm_decoder::llama`](crate::lm_decoder::llama)'s `test_fixture_integrity`).
//!
//! ## The checks
//!
//! `vision::` is the float32 check, ignored and run by name.

/// The family's rows, fixtures and loaders, shared by its checks.
#[macro_use]
mod support;

pub use support::*;

/// Llama 3.2 Vision in float32, on the CPU, run by name.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod vision;
