//! # Whisper cross-check against a pretrained ONNX reference.
//!
//! Validates [`bunsen`]'s Whisper implementation against an independent one,
//! generated from `onnx-community/whisper-base` by `burn_onnx::ModelGen`. Both
//! run inside `burn`, so a disagreement is a bunsen bug rather than a framework
//! difference.
//!
//! ## This family hosts nothing, and generates nothing
//!
//! The checkpoint and vocabularies come through bunsen's own pinned rows,
//! fetched at run time into the weights cache by the tests that read them
//! (feature **`checkpoints`**). The generated reference comes from
//! `bind-whisper-onnx`'s `onnx_gen`, fetched and generated at build time,
//! with the bundle the conversion is cross-checked with: `base.pt`, the
//! vocabularies and `transformers`' `model.safetensors`, laid out as a
//! resource cache (feature **`reference`**, ~725 MB). Both are off by
//! default, so a plain `cargo test` here reaches no network and runs the
//! fixture-integrity checks alone.
//!
//! `cargo validate` (`validation/tools/validate`) runs this family under a
//! profile, which chooses the model (`validation/models.yml`). Every check of
//! it sits under `base` (`base::staged::...`, `base::audio::...`,
//! `base::bundled::...`):
//!
//! ```sh
//! cd validation && cargo validate run --profile small-core --select asr::whisper::whisper
//! ```
//!
//! `gpu-tests` compiles the tests that run a model on a backend, and a
//! backend feature says which. Pass a backend deliberately:
//! `performance_device()` falls through to `Flex` when none reaches `bunsen`,
//! so a run without one does not fail — it quietly measures the CPU and
//! passes. `--release` matters for the same reason: the work is inside
//! `burn`'s kernels, not in this crate.
//!
//! `WHISPER_ONNX_ENCODER`, `WHISPER_ONNX_DECODER` and `WHISPER_BASE_PT` point
//! the build at local files instead; they are read by
//! `bind-whisper-onnx`' build script, not this family's.
//!
//! ## Why an ONNX reference
//!
//! bunsen's Whisper is a by-inspection transliteration. Its unit tests check it
//! against itself, which cannot catch a shared misreading of the reference —
//! and did not: the encoder was silently wrong in several separate ways until
//! it was stepped against the real implementation. A cross-check pins the whole
//! thing to something with independent provenance.
//!
//! ## Tests
//!
//! * `staged` steps each layer against the reference on synthetic input, so a
//!   disagreement cannot be inherited from upstream.
//! * `audio` runs the composition over real speech and judges it by word error
//!   rate against a ground-truth transcript.
//! * `bundled` runs the kit's pretrained pathway, vocabularies and hook on the
//!   bundle's files, and holds the `transformers` loader on
//!   `openai/whisper-base`'s `model.safetensors` to `base.pt`, under
//!   `reference`.
//!
//! `onnx-community/whisper-base` is a conversion of `OpenAI`'s multilingual
//! `base.pt`, so the two agree only if bunsen's loader and forward pass are
//! both right.

#![cfg_attr(
    not(all(feature = "checkpoints", feature = "gpu-tests")),
    allow(unused)
)]

/// The family's rows, fixtures and loaders, shared by its checks.
mod support;

pub use support::*;

/// `openai/base`'s checks: staged, over real speech, and of the bundle.
#[cfg(test)]
mod base;

/// `openai/tiny`'s checks: the driver's, which CI runs.
#[cfg(test)]
mod tiny;
