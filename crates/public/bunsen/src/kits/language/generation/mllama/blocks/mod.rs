//! # Mllama's modules
//!
//! - [`Mllama`]: the whole model, built from a [`MllamaConfig`]: the vision
//!   encoder, its projection, and a Llama decoder with cross-attention layers.
//! - [`MllamaVisionModel`]: the vision encoder, built from a
//!   [`MllamaVisionConfig`]; its tile embeddings, [`MllamaTileEmbedding`] and
//!   [`MllamaPositionEmbedding`].

mod model;
mod vision;

pub use model::*;
pub use vision::*;
