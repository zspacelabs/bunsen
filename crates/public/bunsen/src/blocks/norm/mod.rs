//! # The norm seam
//!
//! [`BunsenNormalizationConfig`] and [`BunsenNormalization`] are bunsen's
//! normalization layers: the kinds bunsen's blocks use
//! ([`Identity`](BunsenNormalization::Identity),
//! [`Batch`](BunsenNormalization::Batch),
//! [`Group`](BunsenNormalization::Group),
//! [`Layer`](BunsenNormalization::Layer), [`Rms`](BunsenNormalization::Rms),
//! [`EvoS0`](BunsenNormalization::EvoS0), and the channel forms of layer and
//! RMS, [`ChannelLayer`](BunsenNormalization::ChannelLayer) and
//! [`ChannelRms`](BunsenNormalization::ChannelRms)), each burn's layer (or,
//! for `EvoNorm-S0`, [`EvoNormS0`], bunsen's), behind one seam that bunsen
//! owns. A
//! block that takes a norm takes a [`BunsenNormalizationConfig`], so a norm's
//! dtype handling, and later kinds, are bunsen's to change without waiting on
//! burn's releases.
//!
//! - **Half inputs compute in f32.** [`Rms`](BunsenNormalization::Rms)
//!   normalizes an f16 or bf16 input in f32 and narrows it before the gain;
//!   burn's `RmsNorm` divides in the input's dtype.
//!   [`Layer`](BunsenNormalization::Layer) normalizes a half input in f32 and
//!   narrows the result; burn's `LayerNorm` widens f16 alone, as bf16 has f32's
//!   range.
//! - **The parameters meet the input in one dtype.** Each casts its parameters
//!   to the dtype it computes in, so a gain kept in f32 never meets a half
//!   input in one op (burn-flex refuses that; on the cubecl backends it is
//!   wrong: [`burner::dtypes`](crate::burner::dtypes)).
//! - **[`Batch`](BunsenNormalization::Batch) and
//!   [`Group`](BunsenNormalization::Group) are burn's forwards**, over a
//!   `[batch, channels, ...]` input: the conv nets' norms.
//! - **Each kind's features lie on one axis ([`NormAxis`]).** Layer and RMS
//!   normalize the last axis (a token's features); every other kind, the
//!   channel forms included, normalizes axis 1 (a map's channels). A conv block
//!   refuses a last-axis norm
//!   ([`try_check_channels_first`](BunsenNormalizationConfig::try_check_channels_first)),
//!   which on a map would normalize over its last spatial axis.
//! - **The output is the input's dtype**
//!   ([`ResultDType`](crate::burner::module::ResultDType)).
//!
//! Beside the seam, [`GatedNorm`] is a seam norm gated by a second input
//! through an activation seam, `norm(x) ⊙ act(z)`
//! ([`Gate`](crate::burner::module::Gate)): it takes two inputs, so it is a
//! block of its own, not a seam kind. [`GatedNormConfig::rms`] is the gated
//! `DeltaNet`'s output norm, `w · x̂ · silu(z)`.
//!
//! The variants and their configs keep burn's `NormalizationConfig` names,
//! so a config's serde form and a native record's keys are burn's. bunsen's
//! loaders skip enum variants, so a loaded tensor's path names no variant
//! either way.
//!
//! ## Discussion
//!
//! [`Rms`](BunsenNormalization::Rms)'s narrowing before the gain is
//! `transformers`'.

mod evo_norm;
mod gated_norm;
mod layer_norm;
mod normalization;

pub use evo_norm::*;
pub use gated_norm::*;
pub use layer_norm::*;
pub use normalization::*;
