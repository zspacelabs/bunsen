//! # `VoxCPM`'s blocks
//!
//! The Modules a `VoxCPM` model is built from, each with its config (a
//! release's tensors through
//! [`interop::caramel`](super::interop::caramel)).
//!
//! - **Local encoder.** [`VoxCpmLocalEncoder`] (`LocEnc`) and
//!   [`VoxCpmLocalEncoderConfig`]: each patch of latents to one row, a learned
//!   token put first and read back from a bidirectional stack.
//! - **Local diffusion transformer.** [`VoxCpmLocalDit`] (`LocDiT`) and
//!   [`VoxCpmLocalDitConfig`]: a patch's flow velocity from a bidirectional
//!   stack over `[mu, t, cond, x]`; its time conditions per step
//!   ([`time_table`](VoxCpmLocalDit::time_table)), and a patch's guided
//!   velocity as a flow solve's seam ([`VoxCpmLocalDitField`], for
//!   [`ops::flow`](crate::ops::flow)).
//!
//! Both stacks are an
//! [`AttentionLmContractConfig`](crate::kits::language::generation::attention_lm::AttentionLmContractConfig)'s
//! dense stack (`MiniCPM` 4's layer: RMS norms, grouped-query attention with
//! a head width of its own, a `SwiGLU`, `LongRoPE`), every layer's attention
//! bidirectional and the rotary embedding turned in f32.

mod local_dit;
mod local_encoder;

pub use local_dit::*;
pub use local_encoder::*;
