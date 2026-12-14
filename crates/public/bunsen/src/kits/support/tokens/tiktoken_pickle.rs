//! A pickled `tiktoken` `Encoding`, as a [`BunsenTokenizer`].
use alloc::collections::BTreeSet;
use std::path::Path;

use hashbrown::HashMap;
use serde_json::json;
use uast_core::PickleNode;

use crate::{
    data::formats::{
        PickleTree,
        PickleValue,
    },
    errors::{
        BunsenError,
        BunsenResult,
        sys_at,
    },
    kits::support::tokens::{
        BunsenTokenizer,
        byte_level::byte_alphabet,
    },
};

/// `key` of the pickled `Encoding`'s state, or an `InvalidResource` naming
/// it.
fn entry<'a>(
    state: &'a PickleValue,
    key: &str,
) -> BunsenResult<&'a PickleValue> {
    state
        .entry(key)
        .ok_or_else(|| BunsenError::invalid_resource(format!("tokenizer.pkl: no `{key}`")))
}

/// An id, from a pickled int.
fn id_of(value: &PickleValue) -> BunsenResult<u32> {
    match value {
        PickleValue::Int(id) if *id >= 0 && *id <= u32::MAX as i64 => Ok(*id as u32),
        other => Err(BunsenError::invalid_resource(format!(
            "tokenizer.pkl: a token id that is not one: {other:?}"
        ))),
    }
}

impl BunsenTokenizer {
    /// Reads a pickled `tiktoken` `Encoding` file: a nanochat checkpoint's
    /// `tokenizer.pkl`.
    ///
    /// # Errors
    /// [`Sys`](crate::errors::BunsenErrorKind::Sys) or
    /// [`Lookup`](crate::errors::BunsenErrorKind::Lookup) when it cannot be
    /// read; as [`from_tiktoken_pickle`](Self::from_tiktoken_pickle).
    pub fn from_tiktoken_pickle_file(path: &Path) -> BunsenResult<Self> {
        let bytes = std::fs::read(path).map_err(sys_at("read", path))?;
        Self::from_tiktoken_pickle(&bytes).map_err(|e| e.context(path.display()))
    }

    /// Reads a pickled `tiktoken` `Encoding`, as the `tokenizer.json`
    /// `transformers`' tiktoken converter writes for it, so it encodes as
    /// `tiktoken` does (nanochat's `RustBPETokenizer`).
    ///
    /// `uast-pickle` reads the `Encoding`'s state, the dict its `BUILD` sets
    /// (or a pickle of that dict alone), as data (the class is not looked
    /// up, and nothing in it runs): the split pattern, `pat_str`; the
    /// merge-ranked vocabulary, `mergeable_ranks`, each piece's rank its id;
    /// and the special tokens (`<|bos|>`, `<|user_start|>`, ...), after the
    /// ranks. The `tokenizer.json` has:
    ///
    /// - no normalizer;
    /// - a `Split` on `pat_str`, then a byte-level pre-tokenizer;
    /// - a byte-level BPE whose vocabulary is the ranks', in GPT-2's byte
    ///   alphabet, and whose merges are every split of a piece into two pieces,
    ///   in the order of the piece's rank, then of the parts' ranks. A piece of
    ///   the split text that is itself a token is that token, unmerged
    ///   (`ignore_merges`), as `tiktoken` looks a piece up whole before merging
    ///   it;
    /// - the special tokens, as special added tokens;
    /// - a byte-level decoder, which renders bytes that are not UTF-8 as
    ///   replacement characters, as `tiktoken`'s `decode` does.
    ///
    /// Upstream's `encode` is `tiktoken`'s `encode_ordinary`, a special
    /// token's spelling in it text:
    /// [`encode_plain`](crate::kits::support::tokens::Tokenizer::encode_plain).
    ///
    /// # Errors
    /// [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource)
    /// when it does not unpickle to an `Encoding`'s state (`pat_str`,
    /// `mergeable_ranks`, `special_tokens`), when a byte has no token, or
    /// when two tokens share an id; as [`from_json`](Self::from_json).
    pub fn from_tiktoken_pickle(pickle: &[u8]) -> BunsenResult<Self> {
        let tree = PickleTree::parse(pickle).map_err(|e| e.context("tokenizer.pkl"))?;
        let root = tree.root().ok_or_else(|| {
            BunsenError::invalid_resource("tokenizer.pkl: not a tiktoken Encoding: an empty pickle")
        })?;
        let state = tree.object_state(root).unwrap_or(root);
        let state = match tree.value(state) {
            state @ PickleValue::Dict(_) => state,
            other => {
                return Err(BunsenError::invalid_resource(format!(
                    "tokenizer.pkl: not a tiktoken Encoding's state: a {}",
                    match (other, tree.kind(state)) {
                        (PickleValue::None, _) => "None",
                        (_, Some(PickleNode::List)) => "list",
                        (_, Some(PickleNode::Tuple)) => "tuple",
                        _ => "value that is not a dict",
                    }
                )));
            }
        };
        let PickleValue::Str(pattern) = entry(&state, "pat_str")? else {
            return Err(BunsenError::invalid_resource(
                "tokenizer.pkl: `pat_str` is not a string",
            ));
        };
        let PickleValue::Dict(mergeable_ranks) = entry(&state, "mergeable_ranks")? else {
            return Err(BunsenError::invalid_resource(
                "tokenizer.pkl: `mergeable_ranks` is not a dict",
            ));
        };
        let PickleValue::Dict(special_tokens) = entry(&state, "special_tokens")? else {
            return Err(BunsenError::invalid_resource(
                "tokenizer.pkl: `special_tokens` is not a dict",
            ));
        };

        let mut ids: BTreeSet<u32> = BTreeSet::new();
        let mut claim = |id: u32| -> BunsenResult<()> {
            if !ids.insert(id) {
                return Err(BunsenError::invalid_resource(format!(
                    "tokenizer.pkl: two tokens with the id {id}"
                )));
            }
            Ok(())
        };
        let mut ranks: HashMap<&[u8], u32> = HashMap::new();
        for (piece, rank) in mergeable_ranks {
            let PickleValue::Bytes(piece) = piece else {
                return Err(BunsenError::invalid_resource(
                    "tokenizer.pkl: a merge-ranked piece that is not bytes",
                ));
            };
            let rank = id_of(rank)?;
            claim(rank)?;
            ranks.insert(piece.as_slice(), rank);
        }
        let mut specials = Vec::new();
        for (name, id) in special_tokens {
            let PickleValue::Str(name) = name else {
                return Err(BunsenError::invalid_resource(
                    "tokenizer.pkl: a special token whose name is not a string",
                ));
            };
            let id = id_of(id)?;
            claim(id)?;
            specials.push((id, name.clone()));
        }
        specials.sort();
        if let Some(b) = (0..=255u8).find(|&b| !ranks.contains_key([b].as_slice())) {
            return Err(BunsenError::invalid_resource(format!(
                "tokenizer.pkl: no token for the byte {b:#04x}"
            )));
        }

        let alphabet = byte_alphabet();
        let spell =
            |piece: &[u8]| -> String { piece.iter().map(|&b| alphabet[b as usize]).collect() };
        let mut pieces: Vec<(&[u8], u32)> = ranks.iter().map(|(&p, &r)| (p, r)).collect();
        pieces.sort_by_key(|&(_, rank)| rank);
        let mut vocab = serde_json::Map::new();
        let mut merges = Vec::new();
        for &(piece, rank) in &pieces {
            vocab.insert(spell(piece), json!(rank));
            let mut splits: Vec<(u32, u32, usize)> = (1..piece.len())
                .filter_map(|at| {
                    let left = ranks.get(&piece[..at])?;
                    let right = ranks.get(&piece[at..])?;
                    Some((*left, *right, at))
                })
                .collect();
            splits.sort();
            merges.extend(
                splits
                    .into_iter()
                    .map(|(_, _, at)| json!([spell(&piece[..at]), spell(&piece[at..])])),
            );
        }
        let added: Vec<serde_json::Value> = specials
            .iter()
            .map(|(id, name)| {
                json!({
                    "id": id, "content": name, "special": true, "single_word": false,
                    "lstrip": false, "rstrip": false, "normalized": false
                })
            })
            .collect();
        let byte_level = json!({
            "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false,
            "use_regex": false
        });
        let tokenizer_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added,
            "normalizer": null,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated",
                 "invert": false},
                byte_level,
            ]},
            "post_processor": null,
            "decoder": byte_level,
            "model": {
                "type": "BPE", "dropout": null, "unk_token": null,
                "continuing_subword_prefix": null, "end_of_word_suffix": null,
                "fuse_unk": false, "byte_fallback": false, "ignore_merges": true,
                "vocab": vocab, "merges": merges
            }
        });
        Self::from_json(&tokenizer_json.to_string())
            .map_err(|e| e.context("tokenizer.pkl, as a tokenizer.json"))
    }
}

#[cfg(test)]
mod tests {
    use uast_pickle::{
        PickleGraph,
        PickleWriter,
        Protocol,
    };

    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        kits::support::tokens::{
            Detokenizer,
            Tokenizer,
            testing::toy_tiktoken_pickle,
        },
    };

    /// A pickled `tiktoken` encoding encodes as `tiktoken` does (a whole piece
    /// unmerged, special spellings as text in `encode_plain`) and decodes back,
    /// bytes that are not UTF-8 as replacement characters.
    #[test]
    fn test_encode_and_decode() {
        let tok = BunsenTokenizer::from_tiktoken_pickle(&toy_tiktoken_pickle()).unwrap();
        // `toy_tiktoken_pickle`: 256 bytes, 4 merged pieces, 5 specials.
        assert_eq!(tok.len(), 256 + 4 + 5);
        assert_eq!(tok.token_id("<|bos|>"), Some(260));
        assert_eq!(
            tok.encode_plain("hello").unwrap(),
            [259],
            "`hello` is one token"
        );
        assert_eq!(tok.encode_plain("hell").unwrap(), [258]);
        assert_eq!(tok.encode_plain("hellohe").unwrap(), [259, 256]);
        assert_eq!(tok.encode_plain("").unwrap(), Vec::<i64>::new());
        let ids = tok.encode_plain("hello world").unwrap();
        assert_eq!(ids[0], 259);
        assert_eq!(tok.detokenize(&ids).unwrap(), "hello world");
        // A special token's spelling is text, as `encode_ordinary` has it.
        assert!(tok.encode_plain("<|bos|>").unwrap().len() > 1);
        assert_eq!(tok.encode("<|bos|>hello").unwrap(), [260, 259]);
        assert_eq!(tok.detokenize(&[260, 259]).unwrap(), "<|bos|>hello");
        // Bytes that are not UTF-8 decode as a replacement character.
        assert_eq!(tok.detokenize(&[0xC3]).unwrap(), "\u{FFFD}");
        let ids = tok.encode_plain("é").unwrap();
        assert_eq!(ids, [0xC3, 0xA9]);
        assert_eq!(tok.detokenize(&ids).unwrap(), "é");
    }

    /// A pickle that is not an `Encoding`'s state dict, and bytes that are not
    /// a pickle, are `InvalidResource`, each saying which.
    #[test]
    fn test_refuses_what_is_not_an_encoding() {
        let mut graph = PickleGraph::new();
        let list = graph.holding(PickleNode::List, Vec::new());
        let tree = graph.into_tree(list, Protocol::DEFAULT).unwrap();
        let not_a_dict = PickleWriter::write(&tree, None).unwrap();
        ErrorMatcher::invalid_resource()
            .message_contains("not a tiktoken Encoding's state: a list")
            .assert_err(&BunsenTokenizer::from_tiktoken_pickle(&not_a_dict));
        ErrorMatcher::invalid_resource()
            .message_contains("not a pickle")
            .assert_err(&BunsenTokenizer::from_tiktoken_pickle(b"junk"));
    }
}
