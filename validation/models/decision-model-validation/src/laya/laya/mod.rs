//! # Laya cross-check against upstream.
//!
//! Validates [`bunsen`]'s Laya (`kits::language::decision::laya`), its
//! `ModernBERT` encoder (`kits::language::encoders::modernbert`) with it,
//! against upstream's own decision model (`rl_common.py` and `rl_agent_api.py`
//! of `convaiinnovations/laya`), in float32, on each of its three checkpoints,
//! [`ROWS`]: for every question of every case, bunsen's prompt is upstream's
//! (the ids and the option markers, through bunsen's `BunsenTokenizer`);
//! its encoder's states at the first token and each marker are upstream's;
//! its option and act logits are upstream's; and its calibrated answers,
//! every question of a case decided in one padded batch, are upstream's
//! probabilities.
//!
//! ## This family hosts nothing
//!
//! The checkpoints come through bunsen's own pinned rows, fetched at run time
//! into the weights cache by the tests that read them (feature
//! **`checkpoints`**), which is off by default. No Laya file is committed:
//! the fixture is texts, ids and recorded tensors
//! (`validation/tools/gen_laya_fixtures.py` writes it):
//!
//! - `testdata/laya/laya/upstream.json`: for each row, its cases (a state and
//!   its questions) and, for each question, upstream's prompt, encoder states,
//!   logits and probabilities, each question run alone.
//!
//! `cargo validate` (`validation/tools/validate`) runs this family under a
//! profile (`validation/models.yml`). Every test of a model has the model's
//! id in its path (`upstream::laya`), which is how a profile's filter keeps
//! or drops it:
//!
//! ```sh
//! cd validation && cargo validate run --profile medium-core --select decision::laya::laya
//! ```

#![cfg_attr(not(feature = "checkpoints"), allow(unused))]

/// The family's rows, fixtures and loaders, shared by its checks.
#[macro_use]
mod support;

pub use support::*;

#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod upstream;
