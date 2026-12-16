//! [`HybridMixerKind`], which mixer a hybrid stack's layer takes.

use burn::config::Config;

/// A hybrid stack's layer's token mixer: linear attention or full attention
/// (`transformers`' `layer_types`: `linear_attention`, `full_attention`).
#[derive(Config, Copy, Debug, PartialEq, Eq)]
pub enum HybridMixerKind {
    /// A gated `DeltaNet`: linear attention, with a state in place of a KV
    /// history.
    Linear,

    /// Causal self-attention over every earlier position.
    Full,
}
