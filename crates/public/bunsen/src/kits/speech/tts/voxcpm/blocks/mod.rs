//! # `VoxCPM`'s blocks
//!
//! The Modules a `VoxCPM` model is built from, each with its config (a
//! release's tensors through
//! [`interop::caramel`](super::interop::caramel)).
//!
//! - **Language models.** [`VoxCpmBackbone`] and [`VoxCpmBackboneConfig`]: the
//!   base and residual language models over the text and the patches, the
//!   quantization of the base model's output, the projections joining them to
//!   the local stacks, and the stop head; a decode's start over a voice's
//!   stored key/value prefixes ([`VoxCpmKvPrefix`],
//!   [`prefill`](VoxCpmBackbone::prefill)) and its steps
//!   ([`step`](VoxCpmBackbone::step)), its state a [`VoxCpmBackboneState`].
//! - **Local encoder.** [`VoxCpmLocalEncoder`] (`LocEnc`) and
//!   [`VoxCpmLocalEncoderConfig`]: each patch of latents to one row, a learned
//!   token put first and read back from a bidirectional stack.
//! - **Local diffusion transformer.** [`VoxCpmLocalDit`] (`LocDiT`) and
//!   [`VoxCpmLocalDitConfig`]: a patch's flow velocity from a bidirectional
//!   stack over `[mu, t, cond, x]`; its time conditions per step
//!   ([`time_table`](VoxCpmLocalDit::time_table)), and a patch's guided
//!   velocity as a flow solve's seam ([`VoxCpmLocalDitField`], for
//!   [`ops::flow`](crate::ops::flow)).
//! - **The model.** [`VoxCpmModel`] and [`VoxCpmModelConfig`]: the three parts,
//!   joined, with the patch size and the most positions a decode's caches hold.
//! - **The vocoder.** [`VoxCpmVocoderConfig`]: latents to a waveform, a
//!   [`DacDecoder`](crate::blocks::signals::DacDecoder) with `VoxCPM`'s
//!   options.
//!
//! Every stack is an
//! [`AttentionLmContractConfig`](crate::kits::language::generation::attention_lm::AttentionLmContractConfig)'s
//! dense stack (`MiniCPM` 4's layer: RMS norms, grouped-query attention with
//! a head width of its own, a `SwiGLU`, `LongRoPE`), the rotary embedding
//! turned in f32: the language models' causal (the residual model's
//! unrotated, as Caramel-2's), the local stacks' bidirectional.

mod backbone;
mod local_dit;
mod local_encoder;
mod model;
mod vocoder;

pub use backbone::*;
pub use local_dit::*;
pub use local_encoder::*;
pub use model::*;
pub use vocoder::*;
