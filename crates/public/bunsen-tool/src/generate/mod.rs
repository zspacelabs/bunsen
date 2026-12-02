//! Text continuation with a language model that has no chat template: a
//! base model's prompt in, its continuation out, as `bunsen-tool generate`
//! runs it.
//!
//! - [`GenerateFamily`]: the kits whose checkpoints continue text, each a
//!   [`LmDecoderModel`](bunsen::blocks::transformers::models::language_decoder::LmDecoderModel):
//!   `OLMo` (Olmicro, and its training checkpoints as `row@revision`), Llama,
//!   Qwen3, Qwen3.5 and Gemma, a template or not.
//! - [`PlainText`]: the prompt as it is, encoded: the
//!   [`ChatRenderer`](crate::chat::ChatRenderer) a continuation runs a
//!   [`ChatSession`](crate::chat::ChatSession) through, in place of a chat
//!   template.
//! - [`GenerateCommand`]: the command.
//!
//! ```text
//! bunsen-tool generate "The lighthouse keeper climbed the stairs every evening, and"
//! bunsen-tool generate --model olmicro-2.7b-base --device cuda --max-new-tokens 64 "Once"
//! bunsen-tool generate --model olmicro-275m-base@stage1-step0161186 "Once"
//! bunsen-tool generate --model list
//! ```

mod generate_command;
mod generate_family;
mod plain_text;

pub use generate_command::*;
pub use generate_family::*;
pub use plain_text::*;
