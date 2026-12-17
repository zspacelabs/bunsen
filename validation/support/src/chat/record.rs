//! The cases a chat fixture records: conversations, renders and sessions.

use bunsen::kits::support::decoding::SearchConfig;
use bunsen_tool::language::chat::{
    ChatMessage,
    ChatSessionConfig,
};
use serde::Deserialize;

/// One turn of a recorded conversation.
#[derive(Debug, Deserialize)]
pub struct MessageCase {
    /// `system`, `user` or `assistant`.
    pub role: String,
    /// The turn's text; for an assistant, its answer.
    pub content: String,
    /// An assistant's thinking, kept apart, where the fixture records it.
    #[serde(default)]
    pub reasoning_content: Option<String>,
}

impl MessageCase {
    /// The turn, as a chat template reads it.
    pub fn chat_message(&self) -> ChatMessage {
        ChatMessage {
            role: self.role.clone(),
            content: self.content.clone(),
            reasoning_content: self.reasoning_content.clone(),
        }
    }
}

/// One conversation, rendered by the reference's chat template.
#[derive(Debug, Deserialize)]
pub struct TemplateCase {
    /// The conversation's name.
    pub name: String,
    /// The conversation.
    pub messages: Vec<MessageCase>,
    /// Whether the assistant's next turn is opened.
    pub add_generation_prompt: bool,
    /// The template's thinking switch (Qwen3's); `None` when it was not
    /// passed.
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    /// What the reference rendered (`apply_chat_template`).
    pub text: String,
    /// The text's ids.
    pub ids: Vec<i64>,
}

/// One session of the reference's greedy chat replies: a user turn at a
/// time, each answered before the next.
#[derive(Debug, Deserialize)]
pub struct SessionRecord {
    /// The session's name.
    pub name: String,
    /// The template's thinking switch (Qwen3's); `None` when it was not
    /// passed.
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    /// The most tokens a reply generates.
    pub budget: usize,
    /// Each turn and the reference's reply.
    pub replies: Vec<ReplyRecord>,
}

impl SessionRecord {
    /// The config a session replays the record under: a greedy search, the
    /// record's thinking switch and budget, and a cache of `context`
    /// positions (`None`, the checkpoint's trained length).
    pub fn config(
        &self,
        context: Option<usize>,
    ) -> ChatSessionConfig {
        ChatSessionConfig::new()
            .with_search(Some(SearchConfig::new()))
            .with_enable_thinking(self.enable_thinking)
            .with_max_new_tokens(self.budget)
            .with_context(context)
    }
}

/// One turn of a [`SessionRecord`].
#[derive(Debug, Deserialize)]
pub struct ReplyRecord {
    /// The user's message.
    pub user: String,
    /// The rendered conversation's ids.
    pub prompt_ids: Vec<i64>,
    /// The reply's ids, its stop token last when one ended it.
    pub ids: Vec<i64>,
    /// The reply's text, its stop token left out.
    pub text: String,
    /// Each step's top-1 minus top-2 logit.
    pub margins: Vec<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A message reads its thinking where the fixture records it, and the
    /// chat message carries it.
    #[test]
    fn test_message_case_chat_message() {
        let plain: MessageCase =
            serde_json::from_str(r#"{"role": "user", "content": "hi"}"#).unwrap();
        assert_eq!(plain.chat_message(), ChatMessage::user("hi"));
        let thinking: MessageCase = serde_json::from_str(
            r#"{"role": "assistant", "content": "a", "reasoning_content": "r"}"#,
        )
        .unwrap();
        assert_eq!(
            thinking.chat_message(),
            ChatMessage::assistant("a").with_reasoning("r")
        );
    }

    /// A session without a thinking switch reads it as absent; its config
    /// is greedy, under its budget and the given context.
    #[test]
    fn test_session_record_config() {
        let record: SessionRecord =
            serde_json::from_str(r#"{"name": "s", "budget": 7, "replies": []}"#).unwrap();
        assert_eq!(record.enable_thinking, None);
        let config = record.config(Some(64));
        assert_eq!(config.max_new_tokens, 7);
        assert_eq!(config.enable_thinking, None);
        assert_eq!(config.context, Some(64));
        assert!(config.search.is_some());
        let record: SessionRecord = serde_json::from_str(
            r#"{"name": "s", "enable_thinking": false, "budget": 7, "replies": []}"#,
        )
        .unwrap();
        assert_eq!(record.config(None).enable_thinking, Some(false));
        assert_eq!(record.config(None).context, None);
    }
}
