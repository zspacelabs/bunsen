//! # The LM crates' chat checks
//!
//! What the language-model validation crates share of their chat checks
//! (feature `chat`): the cases a chat fixture records, and the session check
//! that holds `bunsen_tool::language::chat`'s sessions to the reference's
//! greedy chat replies.
//!
//! - [`MessageCase`] and [`TemplateCase`]: a conversation, and its render by
//!   the reference's chat template.
//! - [`SessionRecord`] and [`ReplyRecord`]: a session of the reference's greedy
//!   chat replies, turn by turn.
//! - [`assert_chat_sessions`]: a row's sessions held to its records;
//!   [`SESSION_CONTEXT`], the positions a `transformers` crate's sessions hold.
//!
//! A crate's `chat.json` record (which cases it holds, and what more its
//! reference states) is the crate's own.

mod record;
mod session;

pub use record::*;
pub use session::*;
