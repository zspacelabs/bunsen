//! Language models, as `bunsen-tool language` runs them: one command group
//! per task, each over its module, [`chat`](crate::chat),
//! [`generate`](crate::generate) or [`decide`](crate::decide).
//!
//! - [`LanguageCommandGroup`]: `language <chat|generate|decide>`.
//!   - `language chat <run|repl|list|fetch>`: chat with a Qwen3, Qwen3.5,
//!     Gemma, Llama, nanochat or `OLMoE` checkpoint
//!     ([`ChatCommandGroup`](crate::chat::ChatCommandGroup)).
//!   - `language generate <run|list|fetch>`: a text continued by a base model
//!     ([`GenerateCommandGroup`](crate::generate::GenerateCommandGroup)).
//!   - `language decide <run|list|fetch>`: typed questions about a context,
//!     answered by a Laya decision model
//!     ([`DecideCommandGroup`](crate::decide::DecideCommandGroup)).

mod language_command_group;

pub use language_command_group::*;
