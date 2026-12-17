//! The greedy decodes and tokenizer encodes the LM fixtures record.

use bunsen::support::testing::TensorRecord;
use serde::Deserialize;

/// One greedy decode of the reference (`transformers`, through its own
/// cache): the prompt, what it generated, each step's margin, and the
/// prefill's logits. The optional fields are a fixture's own.
#[derive(Debug, Deserialize)]
pub struct GreedyRecord {
    /// The prompt, where the fixture records its text.
    #[serde(default)]
    pub prompt: Option<String>,
    /// The prompt's ids; empty where a record's prompt is recorded beside it
    /// (a Llama 3.2 Vision decode's are its row's).
    #[serde(default)]
    pub prompt_ids: Vec<i64>,
    /// The generated ids.
    pub ids: Vec<i64>,
    /// The generated text.
    pub text: String,
    /// Each step's top-1 minus top-2 logit.
    pub margins: Vec<f64>,
    /// The prefill's last-position logits, `[1, vocab]`.
    pub last_logits: TensorRecord,
    /// The row's sliding window, for a record decoded past it.
    #[serde(default)]
    pub window: Option<usize>,
    /// How far the `lm_head.weight` the checkpoint carries is from its
    /// `embed_tokens`, where the fixture measured it: a copy, which a tied
    /// loader may drop, is `0`.
    #[serde(default)]
    pub lm_head_vs_embed_max_abs: Option<f64>,
    /// For a bf16 record, how far the reference's float32 prefill logits are
    /// from its bf16 ones: bf16's own error.
    #[serde(default)]
    pub f32_last_logits_max_abs: Option<f64>,
}

/// One text, and the ids the reference's tokenizer encodes it to.
#[derive(Debug, Deserialize)]
pub struct EncodeCase {
    /// The text.
    pub text: String,
    /// Its ids, no special tokens added.
    pub ids: Vec<i64>,
    /// The text the reference decodes the ids to, where the fixture records
    /// it: not always the text (Llama 2's decoder strips one leading space).
    #[serde(default)]
    pub decoded: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A record without the optional fields reads them as absent, and one
    /// with them reads them.
    #[test]
    fn test_greedy_record_optional_fields() {
        let logits = r#""last_logits": {"shape": [1, 2], "sum": 1.0, "abs_sum": 1.0, "stride": 1, "samples": [0.0, 1.0]}"#;
        let bare: GreedyRecord = serde_json::from_str(&format!(
            r#"{{"ids": [1], "text": "a", "margins": [0.5], {logits}}}"#
        ))
        .unwrap();
        assert_eq!(bare.prompt, None);
        assert!(bare.prompt_ids.is_empty());
        assert_eq!(bare.window, None);
        assert_eq!(bare.lm_head_vs_embed_max_abs, None);
        assert_eq!(bare.f32_last_logits_max_abs, None);

        let full: GreedyRecord = serde_json::from_str(&format!(
            r#"{{"prompt": "p", "prompt_ids": [7, 8], "ids": [1], "text": "a",
                "margins": [0.5], "window": 4, "lm_head_vs_embed_max_abs": 0.0,
                "f32_last_logits_max_abs": 0.25, {logits}}}"#
        ))
        .unwrap();
        assert_eq!(full.prompt.as_deref(), Some("p"));
        assert_eq!(full.prompt_ids, [7, 8]);
        assert_eq!(full.window, Some(4));
        assert_eq!(full.lm_head_vs_embed_max_abs, Some(0.0));
        assert_eq!(full.f32_last_logits_max_abs, Some(0.25));
        assert_eq!(full.last_logits.shape, [1, 2]);
    }

    /// An encode case reads its decoded text where the fixture records one.
    #[test]
    fn test_encode_case_decoded() {
        let bare: EncodeCase = serde_json::from_str(r#"{"text": " a", "ids": [1]}"#).unwrap();
        assert_eq!(bare.decoded, None);
        let full: EncodeCase =
            serde_json::from_str(r#"{"text": " a", "ids": [1], "decoded": "a"}"#).unwrap();
        assert_eq!((full.text.as_str(), full.ids), (" a", vec![1]));
        assert_eq!(full.decoded.as_deref(), Some("a"));
    }
}
