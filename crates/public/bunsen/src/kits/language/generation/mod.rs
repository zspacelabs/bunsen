//! # Text generation
//!
//! Whole decoder-only language models, and what generating with them takes.
//! Their parts are elsewhere: attention, the MLP and the rotary embedding in
//! [`crate::blocks::transformers`], the KV cache in
//! [`crate::ops::transformers::attention`]. A kit here assembles them into a
//! model, with its configs and, where it trains on a public corpus, a table
//! of that corpus as a [`data::datasets`](crate::data::datasets) shard set.
//!
//! - [`attention_lm`]: the softmax-attention decoder line: Meta's Llama 2 to
//!   3.2 and Llama Guard 3, the Qwen3 decoders (dense, and their mixtures of
//!   experts) and Ai2's `OLMoE`, each upstream layout read from its
//!   `transformers` checkpoint into the line's one contract,
//!   [`AttentionLmContractConfig`](attention_lm::AttentionLmContractConfig):
//!   `transformers`' `LlamaConfig` with the query/key norm and the experts as
//!   policy. The contract is also the text model of [`mllama`] and of
//!   [`speech::asr::qwen3_asr`](crate::kits::speech::asr::qwen3_asr), and the
//!   talker and code predictor stacks of
//!   [`speech::tts::qwen3_tts`](crate::kits::speech::tts::qwen3_tts).
//! - [`gemma`]: Google's Gemma, generations 1 to 3 (their text models).
//! - [`hybrid_lm`]: the hybrid linear/full-attention decoder line, gated
//!   `DeltaNet` (linear-attention) and gated full-attention layers: the Qwen3.5
//!   decoders (dense, and their mixtures of experts) and Ai2's Olmicro base
//!   models, each upstream layout read from its `transformers` checkpoint into
//!   the line's one contract,
//!   [`HybridLmContractConfig`](hybrid_lm::HybridLmContractConfig):
//!   `transformers`' `Qwen3_5TextConfig` with Olmicro's write-strength scale,
//!   gated-norm epsilon, embedding scale and norm, peri-norms and `NoPE` as
//!   policy.
//! - [`mllama`]: Meta's Llama 3.2 Vision: a vision encoder whose image tokens a
//!   Llama decoder attends to through gated cross-attention layers.
//! - [`nanochat`]: the GPT in karpathy's nanochat, upstream's 2025 and 2026
//!   models: the community checkpoints of both, loaded from upstream's own
//!   files, and the corpus it trains on.
//! - [`pretrained`]: every kit's pretrained pathway as one table,
//!   [`lm_kit_factories`](pretrained::lm_kit_factories) (feature `store`): each
//!   entry's default checkpoint, the `transformers` architectures it builds,
//!   and a load to a type-erased model; and the language model families,
//!   [`lm_families`](pretrained::lm_families), each a set of the catalog's
//!   family groups with its defaults. A family is not a kit: its checkpoints
//!   are loaded by whichever kits build them (`olmo`'s Olmicro rows by
//!   [`hybrid_lm`], its `OLMoE` rows by [`attention_lm`]), and one kit builds
//!   several families' (`attention_lm` the `llama`, `qwen3` and `olmo` rows).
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
pub mod hybrid_lm;
pub mod mllama;
pub mod nanochat;
pub mod pretrained;
