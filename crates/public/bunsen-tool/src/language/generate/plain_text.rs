//! A prompt as it is: the renderer of a text continuation.

use bunsen::{
    errors::{
        BunsenBlame,
        BunsenError,
        BunsenResult,
    },
    kits::support::tokens::Tokenizer,
};

use crate::language::chat::{
    ChatMessage,
    ChatRenderer,
};

/// Renders a conversation of one user message as that message's text,
/// encoded as a document ([`Tokenizer::encode_document`]): no template, only
/// the special tokens the tokenizer adds around a text of its own (Llama's
/// BOS; none for Olmicro's), as `transformers`' `tokenizer(text)`. What a
/// base model continues.
#[derive(Clone, Copy, Debug, Default)]
pub struct PlainText;

impl ChatRenderer for PlainText {
    /// The one message's text, encoded as a document.
    ///
    /// # Errors
    /// [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)/[`User`](bunsen::errors::BunsenBlame::User)
    /// for anything but one user message: a continuation has no turns; as the
    /// tokenizer.
    fn render_prompt(
        &self,
        tokenizer: &dyn Tokenizer,
        messages: &[ChatMessage],
        _enable_thinking: Option<bool>,
    ) -> BunsenResult<Vec<i64>> {
        match messages {
            [message] if message.role == "user" => tokenizer.encode_document(&message.content),
            _ => Err(BunsenError::constraint(format!(
                "a text continuation's prompt is one text, not {} messages",
                messages.len()
            ))
            .with_blame(BunsenBlame::User)),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use bunsen::kits::support::tokens::testing::ToyTokenizer;

    use super::*;

    /// One user message is its text's ids; anything else is refused.
    #[test]
    fn test_plain_text() {
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(ToyTokenizer::new(10, 50, 60));
        let ids = PlainText
            .render_prompt(tokenizer.as_ref(), &[ChatMessage::user("hi")], None)
            .unwrap();
        assert_eq!(ids, tokenizer.encode("hi").unwrap());
        assert!(
            PlainText
                .render_prompt(
                    tokenizer.as_ref(),
                    &[ChatMessage::system("s"), ChatMessage::user("hi")],
                    None
                )
                .is_err()
        );
    }
}
