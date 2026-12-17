//! # Voice activity model validation
//!
//! bunsen's `kits::speech::vad` kits held to independent references, against a
//! Rust model generated from upstream's ONNX graph and upstream's own run: by
//! the group of the model each kit builds, then by family (the kit):
//!
//! - [`silero_vad`] (`silero_vad`).
//!
//! A test's path is its group, its family, then its check and row
//! (`silero_vad::silero_vad::upstream::vad_16k::driver::streams_as_one_call`);
//! `cargo validate run --select vad::silero_vad::silero_vad` runs one family's
//! tests (`validation/README.md`).

pub mod silero_vad;
