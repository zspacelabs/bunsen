//! # nanochat cross-check against upstream nanochat
//!
//! Validates [`bunsen`]'s nanochat (`kits::language::generation::nanochat`)
//! against upstream nanochat's own code (`karpathy/nanochat`), on the community
//! checkpoints of both of its models: `nanochat-students`' d20 base, mid and RL
//! (upstream's 2025 model) and `nitishpandey04`'s d18 base and SFT (its 2026
//! model). Every comparison runs bunsen through its
//! [`NanoChatDecodeState`](bunsen::kits::language::generation::nanochat::NanoChatDecodeState),
//! under each [`KVCacheStorage`].
//!
//! ## This family hosts nothing
//!
//! The checkpoints are upstream's own files (`model_<step>.pt`,
//! `meta_<step>.json`, the tokenizer), through bunsen's pinned rows, fetched
//! at run time into the weights cache by the tests that read them (feature
//! **`checkpoints`**, off by default, so a plain `cargo test` here reaches no
//! network and runs the fixture-integrity checks alone).
//!
//! `cargo validate` (`validation/tools/validate`) runs this family under a
//! profile, which chooses the models (`validation/models.yml`). Every test of a
//! model has the model's id in its path (`greedy::nanochat_d20_rl`,
//! `chat::nanochat_d18_sft::tokenizer`, `bf16::nanochat_d20_base`):
//!
//! ```sh
//! cd validation && cargo validate run --profile medium-core --select generation::nanochat::nanochat
//! ```
//!
//! `gpu-tests` compiles the tests that run a model on a backend, and a
//! backend feature says which; the bf16 checks are a test binary of their
//! own, `cuda_bf16`, which runs on `cuda`.
//!
//! ## The reference
//!
//! There is no independent port of nanochat to hold bunsen to, and need for
//! none: upstream's model is one file of `PyTorch`, run as it is.
//! `testdata/nanochat/nanochat/upstream.json` records, for each row, upstream's
//! code at the row's model's pinned commit (`a088b7a6`, `a3ca42a6`) on the
//! row's own files, on the CPU in float32: a prompt as upstream's tokenizer
//! encodes it, the prefill's last logits, and a greedy decode through
//! upstream's KV cache, with each step's margin.
//! `testdata/nanochat/nanochat/upstream_bf16.json` records the same on CUDA in
//! bf16, as upstream serves there; on `--features cuda` the model is also held
//! in bf16, its bf16 tensors loaded as they are, and checked against it.
//! `validation/tools/gen_nanochat_fixtures.py` writes both.

/// The family's rows, fixtures and loaders, shared by its checks.
#[macro_use]
mod support;

pub use support::*;

/// `bunsen_tool::language::chat`'s nanochat tokenizer against upstream's. Reads
/// the fetched tokenizer files; loads no model.
#[cfg(all(test, feature = "checkpoints"))]
mod chat;

/// `bunsen_tool::language::chat`'s sessions against upstream's greedy chat
/// replies.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod chat_session;

/// bunsen's greedy decodes against upstream's, for every row, in float32.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod greedy;
