//! # Text generation
//!
//! Whole decoder-only language models, and what generating with them takes.
//! Their parts are elsewhere: attention, the MLP and the rotary embedding in
//! [`crate::blocks::transformers`], the KV cache in
//! [`crate::ops::transformers::attention`]. A kit here assembles them into a
//! model, with its configs and, where it trains on a public corpus, a table
//! of that corpus as a [`data::datasets`](crate::data::datasets) shard set.
//!
//! - [`attention_lm`]: the softmax-attention decoder line's one contract,
//!   [`AttentionLmContractConfig`](attention_lm::AttentionLmContractConfig):
//!   `transformers`' `LlamaConfig` with the query/key norm and the experts as
//!   policy.
//! - [`gemma`]: Google's Gemma, generations 1 to 3 (their text models).
//! - [`llama`]: Meta's Llama decoder, Llama 2 to 3.2 (their text models).
//! - [`mllama`]: Meta's Llama 3.2 Vision: a vision encoder whose image tokens a
//!   Llama decoder attends to through gated cross-attention layers.
//! - [`nanochat`]: the GPT in karpathy's nanochat, upstream's 2025 and 2026
//!   models: the community checkpoints of both, loaded from upstream's own
//!   files, and the corpus it trains on.
//! - [`olmo`]: Ai2's `OLMo` family: the Olmicro base models, a hybrid of gated
//!   `DeltaNet` (linear-attention) and gated full-attention layers without
//!   positions.
//! - [`qwen3`]: the Qwen3 decoder: the dense Qwen3 checkpoints, and the text
//!   model of [`speech::asr::qwen3_asr`](crate::kits::speech::asr::qwen3_asr).
//! - [`qwen3_5`]: the dense Qwen3.5 decoder, a hybrid of gated `DeltaNet`
//!   (linear-attention) and gated full-attention layers.
//! - [`pretrained`]: every kit's pretrained pathway as one table,
//!   [`lm_kit_factories`](pretrained::lm_kit_factories) (feature `store`): each
//!   entry's default checkpoint, the `transformers` architectures it builds,
//!   and a load to a type-erased model; and the language model families,
//!   [`lm_families`](pretrained::lm_families), each a set of the catalog's
//!   family groups with its defaults.
//! - [`driver`]: the model-generic parts of a driver that streams a model's
//!   output: text deltas, stop strings, and the cached prefix a multi-turn
//!   session keeps.
//!
//! Tokenizers and training loops are not part of a kit:
//! `examples/train-chat` brings its own (a `wordchipper` tokenizer, burn's
//! `Learner`, and bunsen's optimizer groups) around
//! [`NanoChatGpt`](nanochat::NanoChatGpt).

pub mod attention_lm;
pub mod driver;
pub mod gemma;
pub mod llama;
pub mod mllama;
pub mod nanochat;
pub mod olmo;
pub mod pretrained;
pub mod qwen3;
pub mod qwen3_5;
