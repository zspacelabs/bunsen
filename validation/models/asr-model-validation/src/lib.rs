//! # Speech recognition model validation
//!
//! bunsen's `kits::speech::asr` kits held to independent references, against
//! Rust models generated from upstream's ONNX exports and upstream's own
//! decodes of real speech: by the group of the model each kit builds, then by
//! family (the kit):
//!
//! - [`whisper`] (`whisper`);
//! - [`parakeet`] (`parakeet`);
//! - [`qwen3_asr`] (`qwen3_asr`);
//! - [`voxtral`] (`voxtral`).
//!
//! A test's path is its group, its family, then its check and row
//! (`whisper::whisper::tiny::driver::stream_matches_one_shot`); `cargo validate
//! run --select asr::whisper::whisper` runs one family's tests
//! (`validation/README.md`).

pub mod parakeet;
pub mod qwen3_asr;
pub mod voxtral;
pub mod whisper;
