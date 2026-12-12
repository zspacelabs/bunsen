//! Language models, as `bunsen-tool language` runs them: one command group
//! per task, each over its module, [`chat`](crate::chat),
//! [`generate`](crate::generate) or [`decide`](crate::decide).
//!
//! - [`LanguageCommandGroup`]: `language <chat|generate|decide|probe>`.
//!   - `language chat <run|repl|list|fetch>`: chat with a Qwen3, Qwen3.5,
//!     Gemma, Llama, nanochat or `OLMoE` checkpoint
//!     ([`ChatCommandGroup`](crate::chat::ChatCommandGroup)).
//!   - `language generate <run|list|fetch>`: a text continued by a base model
//!     ([`GenerateCommandGroup`](crate::generate::GenerateCommandGroup)).
//!   - `language decide <run|list|fetch>`: typed questions about a context,
//!     answered by a Laya decision model
//!     ([`DecideCommandGroup`](crate::decide::DecideCommandGroup)).
//!   - `language probe hf:org/repo`: a catalog extension for a Hub repo's
//!     language model ([`LanguageProbeCommand`]).

mod language_command_group;
mod language_probe;

pub use language_command_group::*;
pub use language_probe::*;
