//! [`VoxCpmPromptConfig`]: the ids a take's text is read as.

use alloc::{
    collections::BTreeMap,
    format,
    string::{
        String,
        ToString,
    },
    vec,
    vec::Vec,
};

use burn::config::Config;

use crate::{
    errors::{
        BunsenResult,
        ConstraintError,
    },
    kits::support::tokens::Tokenizer,
};

/// Caramel-2's pause tags and their ids: 200, 500 and 900 milliseconds of
/// silence.
pub const CARAMEL_PAUSE_TAGS: [(&str, i64); 3] =
    [("<p:200>", 73442), ("<p:500>", 73443), ("<p:900>", 73444)];

/// Caramel-2's named tones and their instructions (caramel.py's `STYLES`);
/// `normal` is no instruction.
pub const CARAMEL_TONES: [(&str, &str); 6] = [
    ("normal", ""),
    (
        "thinking",
        "thoughtful and warm, speaking clearly with little pauses",
    ),
    ("happy", "warm, smiling, cheerful tone"),
    (
        "excited",
        "joyful, warm and animated, speaking clearly at an easy pace",
    ),
    ("serious", "serious, lower pitched, slow and restrained"),
    (
        "shout",
        "shouting loudly, projecting the voice over a long distance",
    ),
];

/// The instruction of Caramel-2's tone `name` ([`CARAMEL_TONES`]), or
/// `None` for a name it does not have.
pub fn caramel_tone(name: &str) -> Option<&'static str> {
    CARAMEL_TONES
        .iter()
        .find(|(tone, _)| *tone == name)
        .map(|(_, instruction)| *instruction)
}

/// The ids a `VoxCPM` prompt is laid out of, and its declared inline tags.
///
/// A prompt is, in order ([`ids`](Self::ids)):
///
/// 1. the BOS;
/// 2. the text, an instruction (a tone, for Caramel-2) put before it in
///    parentheses, `({instruction}){text}`, its whitespace runs collapsed to
///    one space and its ends trimmed; split at the declared inline tags, each
///    tag its own id, each other span trimmed and tokenized alone (without
///    special tokens), an empty one skipped;
/// 3. the audio start, after which the patches follow.
///
/// A tag is declared by its literal spelling (Caramel-2's pauses, `<p:200>`,
/// `<p:500>`, `<p:900>`); anything else that looks like a tag is ordinary
/// text. At each place the longest declared tag that starts there is taken.
#[derive(Config, Debug)]
pub struct VoxCpmPromptConfig {
    /// The declared inline tags: each literal spelling, and the id it is read
    /// as.
    pub tags: BTreeMap<String, i64>,

    /// The BOS, first.
    #[config(default = 1)]
    pub bos_id: i64,

    /// The audio start, last: the patches follow it.
    #[config(default = 101)]
    pub audio_start_id: i64,
}

/// A span of a prompt's text: text to tokenize, or a declared tag's id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VoxCpmPromptSpan<'a> {
    /// Text between tags.
    Text(&'a str),

    /// A declared tag.
    Tag(i64),
}

impl VoxCpmPromptConfig {
    /// Caramel-2's prompt: BOS 1, audio start 101, and the pause tags
    /// ([`CARAMEL_PAUSE_TAGS`]).
    pub fn caramel() -> Self {
        Self::new(
            CARAMEL_PAUSE_TAGS
                .iter()
                .map(|(tag, id)| (tag.to_string(), *id))
                .collect(),
        )
    }

    /// The ids of `text`, with `instruction` (a tone) before it, laid out as
    /// the [config](Self) describes. An empty instruction is none.
    ///
    /// Whitespace is Python's (caramel.py's `\s` and `strip`): Unicode white
    /// space, and the four separators `U+001C` to `U+001F`.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a
    /// prompt that is empty once trimmed; as the tokenizer.
    pub fn ids(
        &self,
        tokenizer: &(impl Tokenizer + ?Sized),
        text: &str,
        instruction: Option<&str>,
    ) -> BunsenResult<Vec<i64>> {
        let text = match instruction {
            Some(instruction) if !instruction.is_empty() => format!("({instruction}){text}"),
            _ => text.to_string(),
        };
        let text = collapse_whitespace(&text);
        if text.is_empty() {
            return Err(ConstraintError::zero_or_empty("VoxCpmPromptConfig", "text").into());
        }
        let mut ids = vec![self.bos_id];
        for span in self.split(&text) {
            match span {
                VoxCpmPromptSpan::Tag(id) => ids.push(id),
                VoxCpmPromptSpan::Text(chunk) => {
                    let chunk = chunk.trim_matches(is_python_space);
                    if !chunk.is_empty() {
                        ids.extend(tokenizer.encode(chunk)?);
                    }
                }
            }
        }
        ids.push(self.audio_start_id);
        Ok(ids)
    }

    /// `text` split at the declared tags, scanning from the left; at each
    /// place the longest tag that starts there is taken.
    fn split<'a>(
        &self,
        text: &'a str,
    ) -> Vec<VoxCpmPromptSpan<'a>> {
        let mut tags: Vec<(&str, i64)> = self
            .tags
            .iter()
            .filter(|(tag, _)| !tag.is_empty())
            .map(|(tag, id)| (tag.as_str(), *id))
            .collect();
        tags.sort_by_key(|(tag, _)| core::cmp::Reverse(tag.len()));
        let mut spans = Vec::new();
        let (mut start, mut at) = (0, 0);
        while at < text.len() {
            let rest = &text[at..];
            if let Some((tag, id)) = tags.iter().find(|(tag, _)| rest.starts_with(tag)) {
                if start < at {
                    spans.push(VoxCpmPromptSpan::Text(&text[start..at]));
                }
                spans.push(VoxCpmPromptSpan::Tag(*id));
                at += tag.len();
                start = at;
            } else {
                at += rest.chars().next().map_or(1, char::len_utf8);
            }
        }
        if start < text.len() {
            spans.push(VoxCpmPromptSpan::Text(&text[start..]));
        }
        spans
    }
}

/// Whether `c` is Python's white space (`str.isspace`, `re`'s `\s`): Rust's
/// and the four information separators.
fn is_python_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `text` trimmed, each run of white space within it one space.
fn collapse_whitespace(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for word in text.split(is_python_space).filter(|w| !w.is_empty()) {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::{
        errors::BunsenErrorCategory,
        kits::support::tokens::Detokenizer,
    };

    /// A tokenizer that records each text it encodes and reads it as one id,
    /// `1000 +` the count of texts before it.
    #[derive(Debug, Default)]
    struct Chunks(Mutex<Vec<String>>);

    impl Chunks {
        fn texts(&self) -> Vec<String> {
            self.0.lock().unwrap().clone()
        }
    }

    impl Detokenizer for Chunks {
        fn detokenize(
            &self,
            _ids: &[i64],
        ) -> BunsenResult<String> {
            Ok(String::new())
        }
    }

    impl Tokenizer for Chunks {
        fn encode(
            &self,
            text: &str,
        ) -> BunsenResult<Vec<i64>> {
            let mut texts = self.0.lock().unwrap();
            texts.push(text.to_string());
            Ok(vec![999 + texts.len() as i64])
        }

        fn encode_plain(
            &self,
            text: &str,
        ) -> BunsenResult<Vec<i64>> {
            self.encode(text)
        }

        fn token_id(
            &self,
            _content: &str,
        ) -> Option<i64> {
            None
        }

        fn contains(
            &self,
            _id: i64,
        ) -> bool {
            true
        }

        fn len(&self) -> usize {
            0
        }
    }

    /// BOS, the text, the audio start; the whitespace collapsed and the ends
    /// trimmed before the tokenizer sees it.
    #[test]
    fn test_plain_layout() {
        let prompt = VoxCpmPromptConfig::caramel();
        let tok = Chunks::default();
        let ids = prompt
            .ids(&tok, " \t hello \n\n world.\u{1f}", None)
            .unwrap();
        assert_eq!(ids, [1, 1000, 101]);
        assert_eq!(tok.texts(), ["hello world."]);
    }

    /// The instruction goes first in parentheses, with no space after it;
    /// an empty one is none.
    #[test]
    fn test_instruction() {
        let prompt = VoxCpmPromptConfig::caramel();
        let tok = Chunks::default();
        prompt.ids(&tok, "hello", Some("warm  tone")).unwrap();
        prompt.ids(&tok, "hello", Some("")).unwrap();
        assert_eq!(tok.texts(), ["(warm tone)hello", "hello"]);
        assert_eq!(caramel_tone("happy"), Some("warm, smiling, cheerful tone"));
        assert_eq!(caramel_tone("normal"), Some(""));
        assert_eq!(caramel_tone("whisper"), None);
    }

    /// Each declared tag is its id, wherever it sits; the spans between are
    /// trimmed and tokenized alone, an empty one skipped; an undeclared tag
    /// is text.
    #[test]
    fn test_pause_tags() {
        let prompt = VoxCpmPromptConfig::caramel();
        let tok = Chunks::default();
        let ids = prompt
            .ids(&tok, "a <p:200> b<p:500><p:900>c <p:300> d<p:900>", None)
            .unwrap();
        assert_eq!(ids, [1, 1000, 73442, 1001, 73443, 73444, 1002, 73444, 101]);
        assert_eq!(tok.texts(), ["a", "b", "c <p:300> d"]);

        let tok = Chunks::default();
        assert_eq!(
            prompt.ids(&tok, " <p:500> ", None).unwrap(),
            [1, 73443, 101]
        );
        assert!(tok.texts().is_empty());
    }

    /// The longest declared tag at a place wins.
    #[test]
    fn test_longest_tag() {
        let prompt = VoxCpmPromptConfig::new(
            [("<p>".to_string(), 7), ("<p>>".to_string(), 8)]
                .into_iter()
                .collect(),
        );
        let tok = Chunks::default();
        assert_eq!(
            prompt.ids(&tok, "x<p>>y<p>", None).unwrap(),
            [1, 1000, 8, 1001, 7, 101]
        );
    }

    /// A prompt of only white space is refused.
    #[test]
    fn test_empty() {
        let prompt = VoxCpmPromptConfig::caramel();
        let err = prompt.ids(&Chunks::default(), " \n ", None).unwrap_err();
        assert_eq!(err.category(), BunsenErrorCategory::Constraint);
        assert!(
            prompt
                .ids(&Chunks::default(), "", Some("calm"))
                .is_ok_and(|ids| ids == [1, 1000, 101])
        );
    }
}
