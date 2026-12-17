//! # Speaker diarization model validation
//!
//! bunsen's `kits::speech::diarization` kits held to independent references,
//! against Rust models generated from upstream's ONNX exports and `NeMo`'s own
//! diarization of `AMI` meetings: by the group of the model each kit builds,
//! then by family (the kit):
//!
//! - [`sortformer`] (`sortformer`).
//!
//! A test's path is its group, its family, then its check and row
//! (`sortformer::sortformer::speech::sortformer_v2_1::low_latency_diarizes_like_nemo`); `cargo validate run
//! --select diarization::sortformer::sortformer` runs one family's tests
//! (`validation/README.md`).

pub mod sortformer;
