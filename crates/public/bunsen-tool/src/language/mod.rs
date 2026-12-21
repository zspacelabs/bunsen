//! Language models, as `bunsen-tool language` runs them: one module per task,
//! each with its command group, and the model families they share.
//!
//! - [`LanguageCommandGroup`]: `language <chat|generate|decide|probe>`.
//!   - [`chat`]: `language chat <run|repl|list|fetch>`, chat with a Qwen3,
//!     Qwen3.5, Gemma, Llama, Llama 3.2 Vision (text only), nanochat or `OLMoE`
//!     checkpoint
//!     ([`LanguageChatCommandGroup`](chat::LanguageChatCommandGroup)).
//!   - [`generate`]: `language generate <run|list|fetch>`, a text continued by
//!     a base model
//!     ([`LanguageGenerateCommandGroup`](generate::LanguageGenerateCommandGroup)).
//!   - [`decide`]: `language decide <run|list|fetch>`, typed questions about a
//!     context, answered by a Laya decision model
//!     ([`LanguageDecideCommandGroup`](decide::LanguageDecideCommandGroup)).
//!   - `language probe hf:org/repo`: a catalog extension for a Hub repo's
//!     language model ([`LanguageProbeCommand`]).
//! - [`LmFamily`]: the language model families `chat` and `generate` run.

pub mod chat;
pub mod decide;
pub mod generate;

mod language_command_group;
mod language_probe;
mod lm_family;

pub use language_command_group::*;
pub use language_probe::*;
pub use lm_family::*;
