//! Text continuation with a language model that has no chat template: a
//! base model's prompt in, its continuation out, as `bunsen-tool language
//! generate` runs it.
//!
//! - [`LanguageGenerateTask`]: the checkpoints it chooses among, a family's or
//!   every family's that continues text
//!   ([`LmFamily`](crate::language::LmFamily): `OLMo` (Olmicro, and its
//!   training checkpoints as `row@revision`), Llama, Qwen3, Qwen3.5, Gemma and
//!   Llama 3.2 Vision (its text alone, its Instruct model by default), a
//!   template or not); [`text_model`], a loaded one as a chat model that
//!   continues text.
//! - [`PlainText`]: the prompt as it is, encoded: the
//!   [`ChatRenderer`](crate::language::chat::ChatRenderer) a continuation runs
//!   a [`ChatSession`](crate::language::chat::ChatSession) through, in place of
//!   a chat template.
//! - [`LanguageGenerateCommandGroup`]: `language generate <run|list|fetch>`.
//!
//! ```text
//! bunsen-tool language generate run "The lighthouse keeper climbed the stairs every evening, and"
//! bunsen-tool language generate run --model olmicro-2.7b-base --device cuda --max-new-tokens 64 "Once"
//! bunsen-tool language generate run --model olmicro-275m-base@stage1-step0161186 "Once"
//! bunsen-tool language generate list
//! ```

mod generate_command_group;
mod generate_family;
mod plain_text;

pub use generate_command_group::*;
pub use generate_family::*;
pub use plain_text::*;
