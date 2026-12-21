//! # Olmicro cross-check against `transformers`.
//!
//! Validates [`bunsen`]'s Olmicro (`kits::language::generation::hybrid_lm`)
//! against the checkpoints' own `transformers` remote code
//! (`OlmicroForCausalLM`), its greedy decodes in float32 and in bf16, of
//! every row ([`ROWS`]): the five sizes, 275M to 2.7B, and two training
//! checkpoints of each, its pretraining's and its midtraining's last, loaded
//! as the row's revisions (`olmicro-275m-base@stage1-step0161186`). Every
//! comparison runs bunsen through its decode state, a KV cache for the
//! full-attention layers under each [`KVCacheStorage`] and a state for each
//! linear one: a prefill, which runs the delta rule a chunk at a time, then
//! one step per token. The chunk checks run a prompt of several chunks first.
//! The bf16 checks run on `--features cuda`, bunsen in bf16 too.
//!
//! ## This family hosts nothing
//!
//! The checkpoints come through bunsen's own pinned rows, fetched at run time
//! into the weights cache by the tests that read them (feature
//! **`checkpoints`**), which is off by default. No Olmicro file is committed:
//! the fixtures are ids, texts and logits
//! (`validation/tools/gen_olmicro_fixtures.py` writes them):
//!
//! - `testdata/lm_decoder/olmo/olmicro/transformers.json`: the float32 greedy
//!   decodes, of [`ROWS`];
//! - `testdata/lm_decoder/olmo/olmicro/transformers_chunks.json`: the float32
//!   decodes after a prompt of several of the delta rule's chunks;
//! - `testdata/lm_decoder/olmo/olmicro/transformers_bf16.json`: the bf16
//!   decodes, and how far `transformers`' own bf16 prefill logits are from its
//!   float32 ones;
//! - `testdata/lm_decoder/olmo/olmicro/tokenizer.json`: texts, and the ids the
//!   rows' tokenizer encodes them to.
//!
//! `cargo validate` (`validation/tools/validate`) runs this family under a
//! profile (`validation/models.yml`). Every test of a model has the model's
//! id in its path (`greedy::olmicro_275m_base`, and a revision's with `__`
//! for its `@`: `greedy::olmicro_275m_base__stage1_step0161186`), which is
//! how a profile's filter keeps or drops it:
//!
//! ```sh
//! cd validation && cargo validate run --profile medium-core --select generation::lm_decoder::olmo::olmicro
//! ```

#![cfg_attr(not(feature = "checkpoints"), allow(unused))]

/// The family's rows, fixtures and loaders, shared by its checks.
#[macro_use]
mod support;

pub use support::*;

/// Each row's checkpoint `config.json`, and each revision's. Fetches the
/// configs alone.
#[cfg(all(test, feature = "checkpoints"))]
mod configs;

/// bunsen's tokenizer against `transformers`'. Fetches the tokenizer files
/// alone.
#[cfg(all(test, feature = "checkpoints"))]
mod tokenizer;

/// bunsen's float32 greedy decodes against `transformers`', for every row.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod greedy;

/// bunsen's float32 decodes after a prompt of several chunks against
/// `transformers`'.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod chunks;
