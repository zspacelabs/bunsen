//! # Toy tokenizers, for tests
//!
//! Small tokenizer files in the shapes real checkpoints ship, for tests of
//! code that reads text through a
//! [`Tokenizer`]. Each is the file's
//! contents, for `BunsenTokenizer::from_json` or
//! `BunsenTokenizer::from_tiktoken_pickle` (feature `tokenizer`):
//!
//! - [`toy_sentencepiece_json`]: a `tokenizer.json` as Gemma's is built.
//! - [`toy_byte_level_json`]: a `tokenizer.json` as Qwen3's is built.
//! - `toy_tiktoken_pickle` (feature `tokenizer`): a pickled `tiktoken`
//!   `Encoding`, as nanochat's `tokenizer.pkl` is.
//!
//! And [`ToyTokenizer`], a tokenizer with no file: ids from the characters,
//! rendered back as their numbers, for a toy model whose text table is a few
//! dozen rows.

use serde_json::json;

use crate::{
    errors::BunsenResult,
    kits::support::tokens::{
        Detokenizer,
        Tokenizer,
        byte_level::byte_alphabet,
    },
};

/// A tokenizer with no file, for a toy model's few-dozen-row text table.
///
/// - Encoding: a special's spelling is its id; any other character `c` is
///   `offset + c % modulus` (its code point's).
/// - Decoding: the ids as their numbers, joined by spaces; a toy's tests read
///   ids, not text.
/// - [`token_id`](Tokenizer::token_id) finds the specials; the vocabulary is
///   `0..len`.
#[derive(Debug, Clone, Copy)]
pub struct ToyTokenizer {
    /// The first id a plain character takes.
    pub offset: i64,

    /// How many ids the plain characters share.
    pub modulus: u32,

    /// The vocabulary size.
    pub len: usize,

    /// The special tokens, by spelling.
    pub specials: &'static [(&'static str, i64)],
}

impl ToyTokenizer {
    /// Characters from id `offset`, `modulus` of them, in a vocabulary of
    /// `len`, with no specials.
    pub const fn new(
        offset: i64,
        modulus: u32,
        len: usize,
    ) -> Self {
        Self {
            offset,
            modulus,
            len,
            specials: &[],
        }
    }

    /// This tokenizer with `specials`.
    pub const fn with_specials(
        self,
        specials: &'static [(&'static str, i64)],
    ) -> Self {
        Self { specials, ..self }
    }
}

impl Detokenizer for ToyTokenizer {
    fn detokenize(
        &self,
        ids: &[i64],
    ) -> BunsenResult<String> {
        Ok(ids.iter().map(i64::to_string).collect::<Vec<_>>().join(" "))
    }
}

impl Tokenizer for ToyTokenizer {
    fn encode(
        &self,
        text: &str,
    ) -> BunsenResult<Vec<i64>> {
        let mut ids = Vec::new();
        let mut rest = text;
        while let Some(c) = rest.chars().next() {
            match self.specials.iter().find(|(s, _)| rest.starts_with(s)) {
                Some((s, id)) => {
                    ids.push(*id);
                    rest = &rest[s.len()..];
                }
                None => {
                    ids.push(self.offset + i64::from(u32::from(c) % self.modulus));
                    rest = &rest[c.len_utf8()..];
                }
            }
        }
        Ok(ids)
    }

    fn encode_plain(
        &self,
        text: &str,
    ) -> BunsenResult<Vec<i64>> {
        self.encode(text)
    }

    fn token_id(
        &self,
        content: &str,
    ) -> Option<i64> {
        self.specials
            .iter()
            .find(|(s, _)| *s == content)
            .map(|(_, id)| *id)
    }

    fn contains(
        &self,
        id: i64,
    ) -> bool {
        usize::try_from(id).is_ok_and(|id| id < self.len)
    }

    fn len(&self) -> usize {
        self.len
    }
}

/// A toy SentencePiece-style tokenizer, as Gemma's `tokenizer.json` is
/// built: spaces as `▁`, byte fallback, `<pad>` 0, `<eos>` 1, `<bos>` 2 and
/// `<unk>` 3, and two special tokens after the pieces (`<start_of_turn>`,
/// `<end_of_turn>`).
pub fn toy_sentencepiece_json() -> String {
    let mut vocab: Vec<String> = ["<pad>", "<eos>", "<bos>", "<unk>"]
        .iter()
        .map(ToString::to_string)
        .collect();
    for b in 0..=255u8 {
        vocab.push(format!("<0x{b:02X}>"));
    }
    for piece in [
        "▁", "h", "i", "▁hi", "▁there", "t", "e", "r", "o", "▁to", "model", "user",
    ] {
        vocab.push(piece.to_string());
    }
    let n = vocab.len();
    let merges: Vec<String> = Vec::new();
    let vocab_map: serde_json::Map<String, serde_json::Value> = vocab
        .iter()
        .enumerate()
        .map(|(i, p)| (p.clone(), json!(i)))
        .collect();
    json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": n, "content": "<start_of_turn>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": n + 1, "content": "<end_of_turn>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"},
            {"type": "Fuse"}
        ]},
        "model": {
            "type": "BPE", "dropout": null, "unk_token": "<unk>", "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": true, "byte_fallback": true, "ignore_merges": false,
            "vocab": vocab_map, "merges": merges
        }
    })
    .to_string()
}

/// A toy tokenizer shaped as Llama 2's `tokenizer.json` is written: a
/// normalizer that always prepends `▁` and turns spaces into `▁`, no
/// pre-tokenizer, a BPE over `<unk>` 0, `<s>` 1, `</s>` 2, `▁` 3, `▁▁` 4, `a`
/// 5, `▁a` 6 and `b` 7 (merging `▁ ▁` before `▁ a`), and the `▁`-to-space,
/// byte-fallback, fuse and strip decoder.
pub fn toy_llama2_json() -> String {
    let special = |id: usize, content: &str| {
        json!({"id": id, "content": content, "single_word": false, "lstrip": false,
               "rstrip": false, "normalized": false, "special": true})
    };
    json!({
        "version": "1.0",
        "added_tokens": [special(0, "<unk>"), special(1, "<s>"), special(2, "</s>")],
        "normalizer": {"type": "Sequence", "normalizers": [
            {"type": "Prepend", "prepend": "▁"},
            {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
        ]},
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"},
            {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0}
        ]},
        "model": {
            "type": "BPE", "dropout": null, "unk_token": "<unk>", "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": true, "byte_fallback": true,
            "ignore_merges": false,
            "vocab": {"<unk>": 0, "<s>": 1, "</s>": 2, "▁": 3, "▁▁": 4, "a": 5, "▁a": 6, "b": 7},
            "merges": ["▁ ▁", "▁ a"]
        }
    })
    .to_string()
}

/// A toy byte-level tokenizer, as Qwen3's `tokenizer.json` is built: GPT-2's
/// byte alphabet, a few merges (to `hello`, 259, and ` w`), an NFC
/// normalizer, Qwen's `Split` then `ByteLevel` pre-tokenizer, unused pieces up
/// to 300, and two special tokens (`<|im_start|>` 300, `<|im_end|>` 301).
pub fn toy_byte_level_json() -> String {
    // GPT-2's byte alphabet: each byte's character, its id the byte.
    let alphabet = byte_alphabet();
    let mut vocab: serde_json::Map<String, serde_json::Value> = alphabet
        .iter()
        .enumerate()
        .map(|(b, c)| (c.to_string(), json!(b)))
        .collect();
    let space = alphabet[b' ' as usize];
    let merges = [
        ("h".to_string(), "e".to_string()),
        ("l".to_string(), "l".to_string()),
        ("he".to_string(), "ll".to_string()),
        ("hell".to_string(), "o".to_string()),
        (space.to_string(), "w".to_string()),
    ];
    for (i, (a, b)) in merges.iter().enumerate() {
        vocab.insert(format!("{a}{b}"), json!(256 + i));
    }
    // Unused pieces up to the added tokens, which follow without a gap.
    for id in vocab.len()..300 {
        vocab.insert(format!("<unused{id}>"), json!(id));
    }
    let merges: Vec<String> = merges.iter().map(|(a, b)| format!("{a} {b}")).collect();
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 300, "content": "<|im_start|>", "special": true, "lstrip": false, "rstrip": false, "single_word": false, "normalized": false},
            {"id": 301, "content": "<|im_end|>", "special": true, "lstrip": false, "rstrip": false, "single_word": false, "normalized": false}
        ],
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}, "behavior": "Isolated", "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
        ]},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "",
            "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
            "vocab": vocab, "merges": merges
        }
    })
    .to_string()
}

/// A pickle as `tiktoken` writes an `Encoding` (protocol 4, as
/// `pickle.dump` writes by default): the class `tiktoken.core.Encoding`,
/// made by `NEWOBJ` on no arguments, then `BUILD` with its state; the 256
/// bytes, the merges to `hello` (`he` 256, `ll` 257, `hell` 258, `hello`
/// 259), and nanochat's five layout tokens (`<|bos|>` 260,
/// `<|user_start|>`, `<|user_end|>`, `<|assistant_start|>`,
/// `<|assistant_end|>` 264). Written with `uast-pickle`'s writer.
#[cfg(feature = "tokenizer")]
pub fn toy_tiktoken_pickle() -> Vec<u8> {
    use uast_core::PickleNode;
    use uast_pickle::{
        PickleGraph,
        PickleWriter,
        Protocol,
        VertexId,
    };

    let mut g = PickleGraph::new();
    let dict = |g: &mut PickleGraph, entries: Vec<(VertexId, VertexId)>| {
        let entries = entries
            .into_iter()
            .map(|(k, v)| g.holding(PickleNode::Entry, vec![k, v]))
            .collect();
        g.holding(PickleNode::Dict, entries)
    };

    let mut ranks = Vec::new();
    for b in 0..=255u8 {
        ranks.push((g.bytes(&[b]), g.int(b as i64)));
    }
    for (rank, piece) in ["he", "ll", "hell", "hello"].iter().enumerate() {
        ranks.push((g.bytes(piece.as_bytes()), g.int(256 + rank as i64)));
    }
    let ranks = dict(&mut g, ranks);
    let mut specials = Vec::new();
    for (i, name) in [
        "<|bos|>",
        "<|user_start|>",
        "<|user_end|>",
        "<|assistant_start|>",
        "<|assistant_end|>",
    ]
    .iter()
    .enumerate()
    {
        specials.push((g.str(name), g.int(260 + i as i64)));
    }
    let specials = dict(&mut g, specials);
    let state = vec![
        (g.str("name"), g.str("toy")),
        (
            g.str("pat_str"),
            g.str(r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"),
        ),
        (g.str("mergeable_ranks"), ranks),
        (g.str("special_tokens"), specials),
    ];
    let state = dict(&mut g, state);

    let class = g.global("tiktoken.core", "Encoding");
    let args = g.holding(PickleNode::Tuple, Vec::new());
    let encoding = g.holding(PickleNode::New, vec![class, args]);
    g.fill(encoding, PickleNode::Build, vec![state]);
    let tree = g
        .into_tree(encoding, Protocol::DEFAULT)
        .expect("a pickle of an object and plain values");
    PickleWriter::write(&tree, None).expect("a pickle tree")
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPECIALS: &[(&str, i64)] = &[("<|im_start|>", 40), ("\n", 43)];

    /// A special's spelling is its id, anywhere in the text; any other
    /// character is `offset + c % modulus`; ids render as their numbers.
    #[test]
    fn test_toy_tokenizer_round() {
        let t = ToyTokenizer::new(4, 30, 48).with_specials(SPECIALS);
        // 'a' is 97: 4 + 97 % 30 = 11.
        assert_eq!(t.encode("<|im_start|>a\n").unwrap(), [40, 11, 43]);
        assert_eq!(t.encode_plain("a").unwrap(), [11]);
        assert_eq!(t.detokenize(&[40, 11]).unwrap(), "40 11");
        assert_eq!(t.token_id("\n"), Some(43));
        assert_eq!(t.token_id("a"), None);
        assert_eq!(t.len(), 48);
        assert!(t.contains(47) && !t.contains(48) && !t.contains(-1));
    }
}
