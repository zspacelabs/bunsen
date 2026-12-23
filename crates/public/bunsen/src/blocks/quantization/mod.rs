//! # Quantization
//!
//! The decode side of a neural audio codec's residual vector quantizer (RVQ),
//! codes back to the latent they stand for, and a scalar quantization
//! bottleneck, a latent rounded channel by channel inside a model.
//!
//! - [`EuclideanCodebook`]: a codebook kept as its running sums,
//!   `embedding_sum` and `cluster_usage`; a code's vector is their quotient.
//! - [`ResidualVectorQuantizer`]: codebooks in sequence, each coding what the
//!   ones before left; the decode sums their vectors, then projects.
//! - [`SplitResidualVectorQuantizer`]: two of them, the first codebooks (the
//!   "semantic" ones) apart from the rest, each with its own projection, their
//!   latents added.
//! - [`ScalarQuantizationBottleneck`]: a projection to a narrow latent, each
//!   channel squashed by `tanh` and rounded to one of `2s + 1` levels, and a
//!   projection back (finite scalar quantization, FSQ, at one scale).
//!
//! The vector quantizers' codes are `[B, K, T]` (`K` codebooks over `T`
//! frames) and latents `[B, D, T]`, channels first, as the codecs lay them
//! out. The scalar bottleneck works over its input's last axis, `[..., d]`.
//!
//! ## Discussion
//!
//! Encodec's, DAC's, Mimi's and Qwen3-TTS's codecs quantize so; the split
//! quantizer's "semantic" codebooks are Mimi's. `VoxCPM`'s language model
//! passes its hidden states through the scalar bottleneck.

mod codebook;
mod residual;
mod scalar;

pub use codebook::*;
pub use residual::*;
pub use scalar::*;
