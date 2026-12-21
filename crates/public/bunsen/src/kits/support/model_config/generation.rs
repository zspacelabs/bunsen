//! `GenerationPolicy`: how a chat model generates, as its presets set it.

use serde::{
    Deserialize,
    Serialize,
};
use serde_json::{
    Map,
    Value,
};

/// How a chat model generates a reply: the call-time half of its config,
/// under a `generation` field of a family's config, which its presets and
/// probes patch.
///
/// bunsen carries it uninterpreted: a chat driver reads it. The template
/// kwargs, `enable_thinking` say, are opaque here; what they mean is the
/// chat template's business. A field it is read without takes its default.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GenerationPolicy {
    /// The tokens that end a reply.
    pub stop_ids: Vec<i64>,

    /// How a token is drawn: sampled under these settings, or the argmax when
    /// `None`.
    pub sampling: Option<SamplingPolicy>,

    /// The most tokens a reply generates, when the policy names a cap.
    pub max_new_tokens: Option<usize>,

    /// The chat template's keyword arguments, as the template reads them.
    pub template_kwargs: Map<String, Value>,

    /// The chat template: a file of the checkpoint's, or a template's own
    /// source. `None`: the model has none (a pretrained model, say), and a
    /// chat driver refuses it.
    pub chat_template: Option<ChatTemplateSource>,

    /// How the chat template reads a message's content: a string (the
    /// default), or a list of typed parts, as some templates require
    /// (Llama Guard 3 1B's).
    pub message_content: MessageContent,
}

/// How a chat template reads each message's `content`: what a caller of
/// `transformers`' `apply_chat_template` must pass for it. As a preset patch
/// writes it, `text` or `parts`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MessageContent {
    /// A string.
    #[default]
    Text,

    /// A list of typed parts, a text message's one part
    /// `{"type": "text", "text": ...}`: the multimodal form, which a template
    /// that filters parts by type (`selectattr('type', 'equalto', 'text')`)
    /// reads, and a string would render empty. A system turn's content stays
    /// a string, as `transformers`' callers pass it (Llama 3.2 Vision's
    /// template reads it as one).
    Parts,
}

/// Where a chat model's template comes from: a file the checkpoint carries,
/// or the template's Jinja source itself. As a preset patch writes it, a
/// file is `{file: KEY}` and a source is a string, so a layer that sets one
/// replaces the other whole.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ChatTemplateSource {
    /// A file of the checkpoint's, by its resource key: `chat_template` (a
    /// `chat_template.jinja`), or `tokenizer_config` (the template its
    /// `tokenizer_config.json` holds).
    File {
        /// The file's resource key.
        file: String,
    },

    /// The template's Jinja source: a family's own, or a caller's.
    Inline(String),
}

/// How a token is sampled: a temperature, and the filters before the draw.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SamplingPolicy {
    /// The softmax temperature.
    pub temperature: f64,

    /// Keep the `k` most likely tokens, when set.
    pub top_k: Option<usize>,

    /// Keep the smallest set of tokens holding this much probability, when
    /// set.
    pub top_p: Option<f64>,

    /// Drop the tokens less likely than this share of the most likely, when
    /// set.
    pub min_p: Option<f64>,
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// A policy read without `message_content` reads content as text; a
    /// patch's `parts` turns parts on; another word is refused.
    #[test]
    fn test_message_content() {
        let policy: GenerationPolicy = serde_json::from_value(json!({})).unwrap();
        assert_eq!(policy.message_content, MessageContent::Text);
        let policy: GenerationPolicy =
            serde_json::from_value(json!({"message_content": "parts"})).unwrap();
        assert_eq!(policy.message_content, MessageContent::Parts);
        assert!(
            serde_json::from_value::<GenerationPolicy>(json!({"message_content": "list"})).is_err()
        );
    }
}
