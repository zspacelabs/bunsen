//! [`InlineMarkup`], declared inline tags, and [`MarkupPassthrough`].

use alloc::{
    borrow::Cow,
    format,
    string::String,
    sync::Arc,
    vec::Vec,
};

use burn::config::Config;

use super::{
    BunsenLanguageTag,
    TextNormalizer,
};
use crate::errors::BunsenResult;

/// The inline tags a model reads in its text (Caramel-2's pauses, `<p:200>`,
/// `<p:500>`, `<p:900>`), declared by their literal spellings.
///
/// A declared tag is an atom: a normalizer leaves it as written
/// ([`MarkupPassthrough`]), and a text splitter never cuts it. Anything else
/// that looks like a tag is ordinary text. An empty tag matches nothing.
#[derive(Config, Debug, PartialEq)]
pub struct InlineMarkup {
    /// The declared tags, each a literal spelling.
    #[config(default = "Vec::new()")]
    pub tags: Vec<String>,
}

impl Default for InlineMarkup {
    fn default() -> Self {
        Self::new()
    }
}

/// A span of a text split at its declared tags ([`InlineMarkup::split`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InlineMarkupSpan<'a> {
    /// Text between tags, never empty.
    Text(&'a str),

    /// A declared tag, as written.
    Tag(&'a str),
}

impl<'a> InlineMarkupSpan<'a> {
    /// Its text, as written.
    pub fn as_str(&self) -> &'a str {
        match self {
            Self::Text(text) | Self::Tag(text) => text,
        }
    }
}

impl InlineMarkup {
    /// Whether it declares no tags: then [`split`](Self::split) gives a text
    /// whole.
    pub fn is_empty(&self) -> bool {
        self.tags.iter().all(String::is_empty)
    }

    /// The characters in its longest tag; 0 when it declares none.
    pub fn max_tag_chars(&self) -> usize {
        self.tags
            .iter()
            .map(|tag| tag.chars().count())
            .max()
            .unwrap_or(0)
    }

    /// The declared tag that `text` starts with, the longest when several
    /// do.
    pub fn tag_at<'t>(
        &self,
        text: &'t str,
    ) -> Option<&'t str> {
        self.tags
            .iter()
            .filter(|tag| !tag.is_empty() && text.starts_with(tag.as_str()))
            .map(String::len)
            .max()
            .map(|len| &text[..len])
    }

    /// `text` as spans, in order: its declared tags and the text between
    /// them. Scanning from the left, at each place the longest tag that
    /// starts there is taken. The spans, joined, are `text`.
    pub fn split<'a>(
        &self,
        text: &'a str,
    ) -> Vec<InlineMarkupSpan<'a>> {
        let mut spans = Vec::new();
        let (mut start, mut at) = (0, 0);
        while at < text.len() {
            let rest = &text[at..];
            if let Some(tag) = self.tag_at(rest) {
                if start < at {
                    spans.push(InlineMarkupSpan::Text(&text[start..at]));
                }
                spans.push(InlineMarkupSpan::Tag(tag));
                at += tag.len();
                start = at;
            } else {
                at += rest.chars().next().map_or(1, char::len_utf8);
            }
        }
        if start < text.len() {
            spans.push(InlineMarkupSpan::Text(&text[start..]));
        }
        spans
    }
}

/// A normalizer that passes declared tags through: `inner` normalizes the
/// text between the tags, each span on its own, and each tag is kept byte
/// for byte.
///
/// A text with no declared tag is `inner`'s whole. Each span is normalized
/// alone, so a normalizer that trims, trims each span.
#[derive(Clone, Debug)]
pub struct MarkupPassthrough {
    markup: InlineMarkup,
    inner: Arc<dyn TextNormalizer>,
}

impl MarkupPassthrough {
    /// `inner`, passing the tags of `markup` through.
    pub fn new(
        markup: InlineMarkup,
        inner: Arc<dyn TextNormalizer>,
    ) -> Self {
        Self { markup, inner }
    }

    /// The tags it passes through.
    pub fn markup(&self) -> &InlineMarkup {
        &self.markup
    }

    /// The normalizer of the text between them.
    pub fn inner(&self) -> &Arc<dyn TextNormalizer> {
        &self.inner
    }
}

impl TextNormalizer for MarkupPassthrough {
    /// The inner normalizer's, then `+ markup`: `none + markup`.
    fn name(&self) -> String {
        format!("{} + markup", self.inner.name())
    }

    /// The inner normalizer's.
    fn check_language(
        &self,
        language: Option<&BunsenLanguageTag>,
    ) -> BunsenResult<()> {
        self.inner.check_language(language)
    }

    fn normalize<'a>(
        &self,
        text: &'a str,
        language: Option<&BunsenLanguageTag>,
    ) -> BunsenResult<Cow<'a, str>> {
        let spans = self.markup.split(text);
        if !spans
            .iter()
            .any(|span| matches!(span, InlineMarkupSpan::Tag(_)))
        {
            return self.inner.normalize(text, language);
        }
        let mut out = String::with_capacity(text.len());
        for span in spans {
            match span {
                InlineMarkupSpan::Tag(tag) => out.push_str(tag),
                InlineMarkupSpan::Text(part) => {
                    out.push_str(&self.inner.normalize(part, language)?);
                }
            }
        }
        Ok(if out == text {
            Cow::Borrowed(text)
        } else {
            Cow::Owned(out)
        })
    }
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;

    use super::*;
    use crate::{
        errors::{
            BunsenError,
            testing::ErrorMatcher,
        },
        kits::support::text::{
            TextNormalizerChain,
            TranscriptTextNormalizer,
        },
    };

    fn markup(tags: &[&str]) -> InlineMarkup {
        InlineMarkup::new().with_tags(tags.iter().map(ToString::to_string).collect())
    }

    /// A text splits into its tags and the text between them, in order, the
    /// spans joining back to the text; no tags, or no text, is the text whole
    /// or no spans.
    #[test]
    fn test_spans() {
        let pauses = markup(&["<p:200>", "<p:500>"]);
        let text = "a <p:200> b<p:500><p:200>c";
        let spans = pauses.split(text);
        assert_eq!(
            spans,
            [
                InlineMarkupSpan::Text("a "),
                InlineMarkupSpan::Tag("<p:200>"),
                InlineMarkupSpan::Text(" b"),
                InlineMarkupSpan::Tag("<p:500>"),
                InlineMarkupSpan::Tag("<p:200>"),
                InlineMarkupSpan::Text("c"),
            ]
        );
        assert_eq!(
            spans
                .iter()
                .map(InlineMarkupSpan::as_str)
                .collect::<String>(),
            text
        );
        assert_eq!(pauses.split("plain"), [InlineMarkupSpan::Text("plain")]);
        assert!(pauses.split("").is_empty());
        assert_eq!(
            InlineMarkup::default().split("a <p:200>"),
            [InlineMarkupSpan::Text("a <p:200>")]
        );
        assert!(InlineMarkup::default().is_empty());
        assert!(markup(&[""]).is_empty());
        assert!(!pauses.is_empty());
        assert_eq!(pauses.max_tag_chars(), 7);
        assert_eq!(InlineMarkup::default().max_tag_chars(), 0);
    }

    /// The longest tag starting at a place wins, whatever the declared
    /// order.
    #[test]
    fn test_longest_match() {
        for tags in [["<p>", "<p>>"], ["<p>>", "<p>"]] {
            assert_eq!(
                markup(&tags).split("x<p>>y<p>"),
                [
                    InlineMarkupSpan::Text("x"),
                    InlineMarkupSpan::Tag("<p>>"),
                    InlineMarkupSpan::Text("y"),
                    InlineMarkupSpan::Tag("<p>"),
                ]
            );
        }
    }

    /// A tag inside a word is a tag; an undeclared tag, or a declared one's
    /// prefix, is text; characters of any width scan whole.
    #[test]
    fn test_tag_in_a_word_and_undeclared_tags() {
        let pauses = markup(&["<p:500>"]);
        assert_eq!(
            pauses.split("wo<p:500>rd"),
            [
                InlineMarkupSpan::Text("wo"),
                InlineMarkupSpan::Tag("<p:500>"),
                InlineMarkupSpan::Text("rd"),
            ]
        );
        assert_eq!(
            pauses.split("a <p:300> <p:50 b"),
            [InlineMarkupSpan::Text("a <p:300> <p:50 b")]
        );
        assert_eq!(
            pauses.split("你<p:500>好"),
            [
                InlineMarkupSpan::Text("你"),
                InlineMarkupSpan::Tag("<p:500>"),
                InlineMarkupSpan::Text("好"),
            ]
        );
    }

    /// A config round-trips through its JSON.
    #[test]
    fn test_serde() {
        let pauses = markup(&["<p:200>"]);
        let json = serde_json::to_string(&pauses).unwrap();
        assert_eq!(json, r#"{"tags":["<p:200>"]}"#);
        assert_eq!(serde_json::from_str::<InlineMarkup>(&json).unwrap(), pauses);
    }

    /// The passthrough normalizes the text between tags, each span alone,
    /// and keeps each tag byte for byte; an undeclared tag is normalized as
    /// text; a text of no tags is the inner normalizer's whole.
    #[test]
    fn test_passthrough() {
        let passthrough = MarkupPassthrough::new(
            markup(&["<P:500>", "<Laugh/>"]),
            Arc::new(TranscriptTextNormalizer),
        );
        assert_eq!(passthrough.name(), "transcript + markup");
        assert_eq!(
            passthrough
                .normalize("Hello, <P:500>World!<Laugh/> <X>Ok.", None)
                .unwrap(),
            "hello<P:500>world<Laugh/>xok"
        );
        assert_eq!(
            passthrough.normalize("Hello, World!", None).unwrap(),
            "hello world"
        );
        assert_eq!(passthrough.markup().tags.len(), 2);
        assert_eq!(passthrough.inner().name(), "transcript");
    }

    /// Through the identity, a tagged text is borrowed unchanged.
    #[test]
    fn test_passthrough_identity_borrows() {
        let passthrough = MarkupPassthrough::new(
            markup(&["<p:500>"]),
            Arc::new(TextNormalizerChain::default()),
        );
        assert_eq!(passthrough.name(), "none + markup");
        assert!(matches!(
            passthrough.normalize("a <p:500> b", None).unwrap(),
            Cow::Borrowed("a <p:500> b")
        ));
    }

    #[derive(Debug)]
    struct Refuse;

    impl TextNormalizer for Refuse {
        fn name(&self) -> String {
            "refuse".to_string()
        }

        fn check_language(
            &self,
            _language: Option<&BunsenLanguageTag>,
        ) -> BunsenResult<()> {
            Err(BunsenError::unsupported("no"))
        }

        fn normalize<'a>(
            &self,
            _text: &'a str,
            _language: Option<&BunsenLanguageTag>,
        ) -> BunsenResult<Cow<'a, str>> {
            Err(BunsenError::unsupported("no"))
        }
    }

    /// The inner normalizer's refusals pass through, tagged text or not.
    #[test]
    fn test_passthrough_refusals() {
        let passthrough = MarkupPassthrough::new(markup(&["<p:500>"]), Arc::new(Refuse));
        ErrorMatcher::unsupported().assert_err(&passthrough.check_language(None));
        ErrorMatcher::unsupported().assert_err(&passthrough.normalize("a <p:500> b", None));
        ErrorMatcher::unsupported().assert_err(&passthrough.normalize("a b", None));
    }
}
