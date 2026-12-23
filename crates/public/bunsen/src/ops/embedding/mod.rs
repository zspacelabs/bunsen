//! # Embedding operations
//!
//! Operations on embedding tables, as functions:
//!
//! - [`unembed`] is the tied-embedding output head. It converts a model's final
//!   `[batch, seq_len, d_model]` hidden state into `[batch, seq_len, n_vocab]`
//!   logits by multiplying with the transpose of an embedding weight, so a
//!   model can reuse its input embedding as its output projection (Whisper's
//!   text decoder does). [`EmbeddingArg`] lets it take a burn [`Embedding`], or
//!   that embedding's bare `[n_vocab, d_model]` weight.
//! - [`inverse_frequency_table`] and [`positional_frequency_table`] build the
//!   rotary position embedding (`RoPE`) angle tables.
//! - [`sinusoid_table`] builds the sinusoidal position table of Whisper-style
//!   audio encoders; [`interleaved_sinusoid_table`] the Transformer's absolute
//!   position table, each frequency's sine and cosine side by side (a frame
//!   attention's), and [`interleaved_sinusoid_data`] its values on the host.
//! - [`fourier_grid_features`] builds the sine and cosine features of a 2-d
//!   grid's rows and columns, which `XCiT`'s position encoding projects.
//! - [`TimestepEmbeddingConfig`] embeds one scalar sinusoidally (a diffusion
//!   model's timestep, Voxtral Realtime's delay, `VoxCPM`'s flow time), in the
//!   [`SinusoidOrder`] and over the [`SinusoidDivisor`] it names.
//!
//! burn's [`Embedding`] module is the lookup; these are the operations around
//! it. The embedding *modules* bunsen adds (`RotaryEmbedding`, which caches
//! the `RoPE` tables, and the `iota_embedding` / `identity_embedding` test
//! fixtures, in its `testing` module) are blocks, in
//! [`crate::blocks::transformers::embedding`].
//!
//! [`Embedding`]: burn::nn::Embedding

mod fourier;
mod inverse;
mod rotary_tables;
mod sinusoids;
mod timestep;

pub use fourier::*;
pub use inverse::*;
pub use rotary_tables::*;
pub use sinusoids::*;
pub use timestep::*;
