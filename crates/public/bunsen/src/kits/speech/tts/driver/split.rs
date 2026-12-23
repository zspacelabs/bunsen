//! Long text into takes.

use alloc::{
    string::{
        String,
        ToString,
    },
    vec::Vec,
};
use core::ops::Range;

use crate::kits::support::text::{
    InlineMarkup,
    InlineMarkupSpan,
};

/// Ends a sentence when whitespace or the text's end follows it.
const SENTENCE_ENDS: [char; 4] = ['.', '!', '?', '…'];

/// Ends a sentence on its own (full-width forms, which no space follows).
const WIDE_SENTENCE_ENDS: [char; 3] = ['。', '！', '？'];

/// Ends a clause when whitespace follows it.
const CLAUSE_ENDS: [char; 4] = [',', ';', ':', '—'];

/// Ends a clause on its own.
const WIDE_CLAUSE_ENDS: [char; 3] = ['，', '；', '、'];

/// `text` as takes of at most `max_chars` characters each: trimmed and whole
/// when it fits, else split where speech pauses: sentences packed whole into a
/// take while they fit; a sentence longer than a take, at its clauses; a clause
/// longer than that, at its words; a word longer than that, cut. Line breaks
/// end a sentence. Pieces join with a space, except after a full-width end.
/// Each take is trimmed, and none is empty.
///
/// A sentence end is `.`, `!`, `?` or `…` before whitespace, or a full-width
/// `。`, `！` or `？`. An abbreviation's period ends a sentence too; that
/// changes where a take may end, never what is spoken.
///
/// A tag `markup` declares is an atom, counted by its characters: no split
/// falls inside one, a word is never cut inside one, and a tag's own
/// characters end no sentence or clause. A tag longer than a take is a take
/// of its own, the one take over `max_chars`.
///
/// # Panics
/// For a `max_chars` of 0.
pub fn tts_split_text(
    text: &str,
    max_chars: usize,
    markup: &InlineMarkup,
) -> Vec<String> {
    assert!(max_chars > 0, "a take holds at least one character");
    let whole = text.trim();
    if whole.is_empty() {
        return Vec::new();
    }
    if whole.chars().count() <= max_chars {
        return Vec::from([whole.to_string()]);
    }
    let marked = TtsMarkedText::new(text, markup);
    let mut takes = Vec::new();
    let mut take = String::new();
    for sentence in marked.pieces(0..text.len(), &SENTENCE_ENDS, &WIDE_SENTENCE_ENDS, true) {
        for part in marked.fit(sentence, max_chars) {
            push(&mut takes, &mut take, &part, max_chars);
        }
    }
    if !take.is_empty() {
        takes.push(take);
    }
    takes
}

/// `unit` onto `current`, or onto a fresh one when it would not fit,
/// `current` then finished into `done`. Units join with a space, but after a
/// full-width end, which takes none.
fn push(
    done: &mut Vec<String>,
    current: &mut String,
    unit: &str,
    max_chars: usize,
) {
    let space = !current.is_empty()
        && !current.ends_with(|c| WIDE_SENTENCE_ENDS.contains(&c) || WIDE_CLAUSE_ENDS.contains(&c));
    let joined = current.chars().count() + usize::from(space) + unit.chars().count();
    if !current.is_empty() && joined > max_chars {
        done.push(core::mem::take(current));
    } else if space {
        current.push(' ');
    }
    current.push_str(unit);
}

/// `units` joined (as [`push`] joins them) into parts of at most `max_chars`,
/// in order.
fn pack(
    units: Vec<String>,
    max_chars: usize,
) -> Vec<String> {
    let mut parts = Vec::new();
    let mut part = String::new();
    for unit in units {
        push(&mut parts, &mut part, &unit, max_chars);
    }
    if !part.is_empty() {
        parts.push(part);
    }
    parts
}

/// A text and the byte ranges of its declared tags, which no split enters.
/// Its pieces are byte ranges of the text.
struct TtsMarkedText<'a> {
    text: &'a str,
    /// In order, disjoint.
    tags: Vec<Range<usize>>,
}

impl<'a> TtsMarkedText<'a> {
    /// `text`, its tags those of `markup`.
    fn new(
        text: &'a str,
        markup: &InlineMarkup,
    ) -> Self {
        let mut tags = Vec::new();
        let mut at = 0;
        for span in markup.split(text) {
            let len = span.as_str().len();
            if let InlineMarkupSpan::Tag(_) = span {
                tags.push(at..at + len);
            }
            at += len;
        }
        Self { text, tags }
    }

    /// The tag holding byte `at`, its first byte included.
    fn tag_holding(
        &self,
        at: usize,
    ) -> Option<&Range<usize>> {
        let i = self.tags.partition_point(|tag| tag.end <= at);
        self.tags.get(i).filter(|tag| tag.start <= at)
    }

    /// Whether byte `at` is whitespace outside a tag: where a piece may be
    /// trimmed, or words split.
    fn is_space(
        &self,
        at: usize,
        c: char,
    ) -> bool {
        c.is_whitespace() && self.tag_holding(at).is_none()
    }

    /// `range` with the whitespace at its ends trimmed.
    fn trim(
        &self,
        range: Range<usize>,
    ) -> Range<usize> {
        let piece = &self.text[range.clone()];
        let start = piece
            .char_indices()
            .find(|&(i, c)| !self.is_space(range.start + i, c))
            .map_or(range.end, |(i, _)| range.start + i);
        let end = piece
            .char_indices()
            .rev()
            .find(|&(i, c)| !self.is_space(range.start + i, c))
            .map_or(start, |(i, c)| range.start + i + c.len_utf8());
        start..end.max(start)
    }

    /// The characters in `range`.
    fn chars(
        &self,
        range: &Range<usize>,
    ) -> usize {
        self.text[range.clone()].chars().count()
    }

    /// `range` split after each end in `ends` that whitespace or the range's
    /// end follows, and after each in `wide`; with `lines`, at line breaks
    /// too; never inside a tag. Each piece is trimmed, and none is empty.
    fn pieces(
        &self,
        range: Range<usize>,
        ends: &[char],
        wide: &[char],
        lines: bool,
    ) -> Vec<Range<usize>> {
        let text = &self.text[range.clone()];
        let mut out = Vec::new();
        let mut start = range.start;
        let mut chars = text.char_indices().peekable();
        while let Some((i, c)) = chars.next() {
            let next = chars.peek().map(|&(_, n)| n);
            let at = range.start + i;
            let after = at + c.len_utf8();
            let boundary = self.tag_holding(at).is_none()
                && ((lines && c == '\n')
                    || wide.contains(&c)
                    || (ends.contains(&c) && next.is_none_or(char::is_whitespace)));
            if boundary {
                let piece = self.trim(start..after);
                if !piece.is_empty() {
                    out.push(piece);
                }
                start = after;
            }
        }
        let piece = self.trim(start..range.end);
        if !piece.is_empty() {
            out.push(piece);
        }
        out
    }

    /// `range`'s words: split at whitespace outside tags.
    fn words(
        &self,
        range: Range<usize>,
    ) -> Vec<Range<usize>> {
        let mut out = Vec::new();
        let mut start = None;
        for (i, c) in self.text[range.clone()].char_indices() {
            let at = range.start + i;
            match (self.is_space(at, c), start) {
                (true, Some(s)) => {
                    out.push(s..at);
                    start = None;
                }
                (false, None) => start = Some(at),
                _ => {}
            }
        }
        if let Some(s) = start {
            out.push(s..range.end);
        }
        out
    }

    /// `sentence` as parts of at most `max_chars`: whole, or at its clauses
    /// packed, or at its words packed, or cut.
    fn fit(
        &self,
        sentence: Range<usize>,
        max_chars: usize,
    ) -> Vec<String> {
        if self.chars(&sentence) <= max_chars {
            return Vec::from([self.text[sentence].to_string()]);
        }
        let clauses = self.pieces(sentence.clone(), &CLAUSE_ENDS, &WIDE_CLAUSE_ENDS, false);
        let units: Vec<String> = if clauses.len() > 1 {
            clauses
                .into_iter()
                .flat_map(|clause| self.fit(clause, max_chars))
                .collect()
        } else {
            self.words(sentence)
                .into_iter()
                .flat_map(|word| self.cut(word, max_chars))
                .collect()
        };
        pack(units, max_chars)
    }

    /// `word` cut into pieces of at most `max_chars`, a tag whole: a tag
    /// longer than that is a piece of its own.
    fn cut(
        &self,
        word: Range<usize>,
        max_chars: usize,
    ) -> Vec<String> {
        let mut pieces = Vec::new();
        let (mut start, mut chars) = (word.start, 0);
        let mut at = word.start;
        while at < word.end {
            let atom = match self.tag_holding(at) {
                Some(tag) => at..tag.end.min(word.end),
                None => at..at + self.text[at..].chars().next().map_or(1, char::len_utf8),
            };
            let width = self.chars(&atom);
            if chars > 0 && chars + width > max_chars {
                pieces.push(self.text[start..at].to_string());
                (start, chars) = (at, 0);
            }
            chars += width;
            at = atom.end;
        }
        if start < word.end {
            pieces.push(self.text[start..word.end].to_string());
        }
        pieces
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(
        text: &str,
        max: usize,
    ) -> Vec<String> {
        split_marked(text, max, &InlineMarkup::default())
    }

    /// `text`'s takes under `markup`, each checked: within `max`, trimmed,
    /// not empty, and holding each tag whole.
    fn split_marked(
        text: &str,
        max: usize,
        markup: &InlineMarkup,
    ) -> Vec<String> {
        let takes = tts_split_text(text, max, markup);
        for take in &takes {
            assert!(take.chars().count() <= max, "{take:?} over {max}");
            assert!(!take.is_empty() && take.trim() == take, "{take:?}");
        }
        let tags = |text: &str| {
            markup
                .split(text)
                .into_iter()
                .filter(|span| matches!(span, InlineMarkupSpan::Tag(_)))
                .count()
        };
        assert_eq!(
            takes.iter().map(|take| tags(take)).sum::<usize>(),
            tags(text),
            "a tag was cut: {takes:?}"
        );
        takes
    }

    fn pauses() -> InlineMarkup {
        InlineMarkup::new().with_tags(
            [
                "<p:200>",
                "<p:500>",
                "<p:900>",
                "<pause here>",
                "<breath, long>",
            ]
            .map(String::from)
            .to_vec(),
        )
    }

    /// Text that fits is one take, trimmed and otherwise as it is; none is
    /// no takes.
    #[test]
    fn test_short_text() {
        assert_eq!(split("  Hello there.  ", 300), ["Hello there."]);
        assert_eq!(split("Hello\nthere.", 300), ["Hello\nthere."]);
        assert!(split(" \n ", 300).is_empty());
    }

    /// Sentences pack whole into takes while they fit; a line break ends a
    /// sentence; a period inside a number or before no space is no end.
    #[test]
    fn test_sentences_pack() {
        assert_eq!(
            split("One two. Three four! Five six? Seven.", 20),
            ["One two. Three four!", "Five six? Seven."]
        );
        assert_eq!(split("Line one\nLine two", 9), ["Line one", "Line two"]);
        assert_eq!(split("It costs 3.50 now.", 18), ["It costs 3.50 now."]);
    }

    /// A sentence over a take splits at its clauses, then its words, then
    /// within a word.
    #[test]
    fn test_long_sentences() {
        assert_eq!(
            split("First clause, second clause; third.", 15),
            ["First clause,", "second clause;", "third."]
        );
        assert_eq!(split("aaa bbb ccc ddd", 7), ["aaa bbb", "ccc ddd"]);
        assert_eq!(split("abcdefghij", 4), ["abcd", "efgh", "ij"]);
    }

    /// Full-width ends split with no space after them; characters, not bytes,
    /// are counted.
    #[test]
    fn test_wide_text() {
        assert_eq!(split("你好。世界！", 3), ["你好。", "世界！"]);
        assert_eq!(split("你好。世界！", 6), ["你好。世界！"]);
        assert_eq!(split("一，二，三", 2), ["一，", "二，", "三"]);
    }

    /// A declared tag is never cut: not within a word, not at whitespace
    /// inside it, not at its own clause end; it is counted by its
    /// characters.
    #[test]
    fn test_tags_are_atoms() {
        let pauses = pauses();
        assert_eq!(
            split_marked("ab<p:500>cd", 8, &pauses),
            ["ab", "<p:500>c", "d"]
        );
        assert_eq!(split("ab<p:500>cd", 8), ["ab<p:500", ">cd"]);

        assert_eq!(
            split_marked("one two<pause here>three four", 20, &pauses),
            ["one", "two<pause here>three", "four"]
        );
        assert_eq!(
            split("one two<pause here>three four", 20),
            ["one two<pause", "here>three four"]
        );

        let text = "aaaa<breath, long>bbbb, cccc.";
        assert_eq!(
            split_marked(text, 20, &pauses),
            ["aaaa<breath, long>bb", "bb, cccc."]
        );
        assert_eq!(split(text, 20), ["aaaa<breath,", "long>bbbb, cccc."]);
    }

    /// A tag between sentences goes with the text it touches, and the
    /// takes pack around it as around text.
    #[test]
    fn test_tags_between_sentences() {
        let pauses = pauses();
        assert_eq!(
            split_marked("One two.<p:500> Three four. <p:900>Five.", 16, &pauses),
            ["One two.<p:500>", "Three four.", "<p:900>Five."]
        );
    }

    /// A tag longer than a take is a take of its own, the one take over the
    /// limit.
    #[test]
    fn test_tag_over_a_take() {
        assert_eq!(
            tts_split_text("ab<pause here>cd", 4, &pauses()),
            ["ab", "<pause here>", "cd"]
        );
    }
}
