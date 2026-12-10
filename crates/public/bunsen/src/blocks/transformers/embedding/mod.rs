//! # Embedding blocks
//!
//! - [`RotaryEmbedding`] is rotary position embedding (`RoPE`) as a module.
//!   Built by [`RotaryEmbeddingConfig`], it caches the `cos` and `sin` of
//!   [`positional_frequency_table`] as bare tensors (no parameters).
//!   [`apply`](RotaryEmbedding::apply) rotates a `[B, T, H, D]` query or key,
//!   and [`clip_range`](RotaryEmbedding::clip_range) narrows the tables to the
//!   positions of a decode step. [`CausalSelfAttention`] takes one in its
//!   `forward`; a model can hold one as a field of its module tree.
//! - [`RotarySet`] is a stack's rotary tables: one or more, and which one each
//!   layer applies (a local and a global table, say).
//! - [`TokenEmbedding`] looks tokens up in a table, then, as its
//!   [`TokenEmbeddingConfig`] says, normalizes and scales them.
//! - [`TokenTable`] is that table, whole or, when one buffer of the device
//!   cannot hold it, in row chunks; a tied head projects onto it.
//! - `testing` (behind the `testing` feature) holds `iota_embedding` and
//!   `identity_embedding`, burn `Embedding`s with weights you can check by
//!   hand, as fixtures for tests.
//!
//! The table builders, and [`unembed`] for a tied output head, are operations
//! in [`crate::ops::embedding`].
//!
//! ## Discussion
//!
//! - The `NanoChat` GPT holds a [`RotaryEmbedding`] as a field of its module
//!   tree.
//! - Gemma 3's local and global rotary tables are a two-table [`RotarySet`].
//! - nanochat normalizes its [`TokenEmbedding`]; Gemma scales its.
//!
//! [`positional_frequency_table`]: crate::ops::embedding::positional_frequency_table
//! [`unembed`]: crate::ops::embedding::unembed
//! [`CausalSelfAttention`]: crate::blocks::transformers::attention::csa::CausalSelfAttention
//! [`Embedding`]: burn::nn::Embedding

mod rotary;
mod rotary_set;
mod table;
mod token;

pub use rotary::*;
pub use rotary_set::*;
pub use table::*;
pub use token::*;

#[cfg(any(test, feature = "testing"))]
pub mod testing;
