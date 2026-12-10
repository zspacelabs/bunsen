//! # Transformer blocks
//!
//! The parts of transformer models, and the layers and stacks built from
//! them. A *part* is one sublayer ([`attention`], [`embedding`], [`mlp`]); a
//! *layer* wraps parts in normalization and residuals; a *stack* repeats a
//! layer. A layer or stack lives here when it is generic (what tells its
//! users apart is config: norm placement, which attention, which MLP),
//! however many kits build it; a named model, with its own weights and
//! quirks, stays in its kit and is assembled from these, or wraps a generic
//! model from [`models`].
//!
//! The modules:
//!
//! - [`attention`]:
//!   [`CausalSelfAttention`](attention::csa::CausalSelfAttention), bunsen's
//!   causal self-attention layer (QK-norm, rotary embeddings, grouped-query
//!   attention, an optional KV cache), and the encoders' bidirectional
//!   attentions, relative-position and rotary.
//! - [`conditioning`]: [`AdaptiveScale`](conditioning::AdaptiveScale), a
//!   per-channel scale learned from a conditioning vector (adaptive
//!   normalization), which a decoder layer can apply to its feed-forward's
//!   input.
//! - [`embedding`]: [`RotaryEmbedding`](embedding::RotaryEmbedding), the rotary
//!   position embedding tables as a module, and, in `embedding::testing`
//!   (behind the `testing` feature), two fixture embeddings for tests.
//! - [`encoders`]: bidirectional encoders: a bidirectional
//!   [`DecoderStack`](decoders::stack::DecoderStack) (pre- or post-norm, with
//!   rotary positions or none, windowed or not); and
//!   [`ConformerEncoderConfig`](encoders::conformer::ConformerEncoderConfig),
//!   the Conformer encoder.
//!   [`EncoderTransformer`](encoders::EncoderTransformer) is any of their
//!   stacks, chosen by config.
//! - [`mixers`]: [`TokenMixer`](mixers::TokenMixer), a decoder layer's token
//!   mixer: causal self-attention, or a
//!   [`GatedDeltaNet`](mixers::GatedDeltaNet), the linear attention of a hybrid
//!   stack's linear layers.
//! - [`decoders`]: causal decoder layers:
//!   [`CausalDecoderBlock`](decoders::causal::CausalDecoderBlock), the
//!   decoder-only layer, its variants by config; and
//!   [`CrossDecoderBlock`](decoders::cross::CrossDecoderBlock), the
//!   encoder-decoder layer with cross-attention.
//! - [`head`]: [`LmHead`](head::LmHead), a language model's head: tied to the
//!   token table or its own, with an optional slice, soft-cap and logits dtype.
//! - [`mlp`]: [`TransformerFeedForward`](mlp::TransformerFeedForward), a
//!   layer's position-wise feed-forward sublayer: a
//!   [`BunsenMlp`](crate::blocks::mlp::BunsenMlp) (expand, activate, project
//!   back; [`BunsenMlpConfig::expansion`](crate::blocks::mlp::BunsenMlpConfig::expansion)
//!   is a transformer's usual one), a
//!   [`BunsenGatedMlp`](crate::blocks::mlp::BunsenGatedMlp) (`SwiGLU`,
//!   `GeGLU`), or a mixture of experts.
//! - [`moe`]: the parts of a sparse mixture of experts:
//!   [`ExpertStack`](moe::experts::ExpertStack), a packed stack of `SwiGLU`
//!   experts run through the dispatch seam.
//! - [`models`]: whole models generic over their users, the decoder-only
//!   language model among them
//!   ([`LmDecoderModel`](models::language_decoder::LmDecoderModel): a token
//!   embedding, a decoder stack and a head), which a named model's kit wraps.
//! - [`sublayer`]: [`ResidualSublayer`](sublayer::ResidualSublayer), a residual
//!   sublayer: its branch module and the normalizations around it (input, pre,
//!   post, out).
//!
//! The operations these layers call, and the key/value cache state, are in
//! [`crate::ops::transformers`].
//!
//! ## Discussion
//!
//! - The bidirectional [`DecoderStack`](decoders::stack::DecoderStack) is
//!   Whisper's, Qwen3-ASR's, Sortformer's and `Nemotron-3-Diarization`'s
//!   encoders, and Laya's head; the `FastConformer` is Parakeet's and
//!   Sortformer v2's encoder.
//! - Qwen3.5's hybrid stack has [`GatedDeltaNet`](mixers::GatedDeltaNet) linear
//!   layers.
//! - nanochat's block and Qwen3's decoder layer are configs of
//!   [`CausalDecoderBlock`](decoders::causal::CausalDecoderBlock); Whisper's
//!   text decoder is built from
//!   [`CrossDecoderBlock`](decoders::cross::CrossDecoderBlock)s.

pub mod attention;
pub mod conditioning;
pub mod decoders;
pub mod embedding;
pub mod encoders;
pub mod head;
pub mod mixers;
pub mod mlp;
pub mod models;
pub mod moe;
pub mod sublayer;
