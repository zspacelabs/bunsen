//! # Speech synthesis model validation
//!
//! bunsen's `kits::speech::tts` kits held to independent references, against
//! upstream's own runs: the codecs, the language models' logits, the drivers:
//! by the group of the model each kit builds, then by family (the kit):
//!
//! - [`qwen3_tts`] (`qwen3_tts`);
//! - [`voxcpm`] (`voxcpm`);
//! - [`zonos3`] (`zonos3`).
//!
//! A test's path is its group, its family, then its check and row
//! (`zonos3::zonos3::driver::zonos3_mini::speaks`); `cargo validate run
//! --select tts::zonos3::zonos3` runs one family's tests
//! (`validation/README.md`).

pub mod qwen3_tts;
pub mod voxcpm;
pub mod zonos3;
