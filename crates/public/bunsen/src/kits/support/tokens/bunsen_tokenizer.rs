//! A checkpoint's tokenizer, on the `tokenizers` crate.
use alloc::{
    collections::BTreeMap,
    sync::Arc,
};
use std::path::Path;

use serde_json::Value;

use crate::{
    errors::{
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
        sys_at,
    },
    kits::support::tokens::{
        Detokenizer,
        Tokenizer,
        TokenizersError,
    },
};

/// A checkpoint's tokenizer, on the `tokenizers` crate: `transformers`' own
/// encoder, reading the normalizer, the added tokens, the pre-tokenizer, the
/// model and the decoder from one `tokenizer.json`, so it encodes as
/// `transformers` does by construction: Qwen3's byte-level BPE (an NFC
/// normalizer, a `Split` then `ByteLevel` pre-tokenizer), Gemma's
/// SentencePiece-style BPE with its byte fallback, Laya's `ModernBERT`
/// tokenizer. A pickled `tiktoken` `Encoding` reads as the `tokenizer.json`
/// written for it ([`from_tiktoken_pickle`](Self::from_tiktoken_pickle)):
/// nanochat's.
///
/// A checkpoint's `tokenizer_config.json`, when given, rebuilds a
/// `LlamaTokenizer`'s text pipeline as `transformers` 5 builds its backend:
/// no normalizer, a `Metaspace` pre-tokenizer (prepending `▁` `first`, or
/// `always` under `legacy`, or `never` without `add_prefix_space`) and its
/// decoder. Llama 2's `tokenizer.json` writes a normalizer that always
/// prepends `▁`, which encodes text already opening with a space with one
/// `▁` more than `transformers` does.
/// It also adds its added tokens
/// (`added_tokens_decoder`) that the `tokenizer.json` lacks, at their ids, as
/// `transformers` loads them: a Qwen3 `-Base` checkpoint's `tokenizer.json`
/// omits four (`<tool_response>`, `</tool_response>`, `<think>`, `</think>`)
/// that its `tokenizer_config.json` lists.
///
/// Decoding is the whole sequence's at once (the decoder joins byte-fallback
/// tokens before the UTF-8 decode), special tokens as their spelling.
#[derive(Clone)]
pub struct BunsenTokenizer {
    tokenizer: Arc<tokenizers::Tokenizer>,
    plain: Arc<tokenizers::Tokenizer>,
}

impl core::fmt::Debug for BunsenTokenizer {
    fn fmt(
        &self,
        f: &mut core::fmt::Formatter<'_>,
    ) -> core::fmt::Result {
        f.debug_struct("BunsenTokenizer")
            .field("tokens", &self.len())
            .finish()
    }
}

impl BunsenTokenizer {
    /// Reads a `tokenizer.json`.
    ///
    /// # Errors
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed)
    /// when it cannot be read or does not parse.
    pub fn from_file(tokenizer_json: &Path) -> BunsenResult<Self> {
        Self::from_files(tokenizer_json, None)
    }

    /// Reads a checkpoint's `tokenizer.json`, and its `tokenizer_config.json`
    /// when given.
    ///
    /// # Errors
    /// [`Sys`](crate::errors::BunsenErrorCategory::Sys) or
    /// [`Absent`](crate::errors::BunsenErrorCategory::Absent) when a file cannot
    /// be read; as [`from_json_with_config`](Self::from_json_with_config).
    pub fn from_files(
        tokenizer_json: &Path,
        tokenizer_config_json: Option<&Path>,
    ) -> BunsenResult<Self> {
        let read = |p: &Path| std::fs::read_to_string(p).map_err(sys_at("read", p));
        let tokenizer = read(tokenizer_json)?;
        let config = tokenizer_config_json.map(read).transpose()?;
        Self::from_json_with_config(&tokenizer, config.as_deref())
            .map_err(|e| e.context(tokenizer_json.display()))
    }

    /// Reads a `tokenizer.json`'s contents.
    ///
    /// # Errors
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed)
    /// when it does not parse.
    pub fn from_json(tokenizer_json: &str) -> BunsenResult<Self> {
        Self::from_json_with_config(tokenizer_json, None)
    }

    /// Reads a `tokenizer.json`'s contents, and a `tokenizer_config.json`'s
    /// when given.
    ///
    /// # Errors
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed)
    /// when either does not parse, or the config names an added token the
    /// `tokenizer.json` spells otherwise;
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) when an
    /// added token only the config lists cannot take its id (it is not the
    /// next free one).
    pub fn from_json_with_config(
        tokenizer_json: &str,
        tokenizer_config_json: Option<&str>,
    ) -> BunsenResult<Self> {
        let mut tokenizer: tokenizers::Tokenizer = tokenizer_json
            .parse()
            .map_err(TokenizersError::from)
            .or_category(BunsenErrorCategory::Malformed, "a tokenizer.json")?;
        check_added_ids(&tokenizer, tokenizer_json)?;
        if let Some(config) = tokenizer_config_json {
            let value: Value = serde_json::from_str(config)
                .or_category(BunsenErrorCategory::Malformed, "a tokenizer_config.json")?;
            llama_backend(&mut tokenizer, &value)?;
            add_config_tokens(&mut tokenizer, config)?;
        }
        Ok(Self::new(tokenizer))
    }

    /// Builds a `transformers` `Qwen2Tokenizer` checkpoint's tokenizer from
    /// its slow files, as `transformers`' `Qwen2Converter` builds the fast
    /// one, for a repository that ships no `tokenizer.json` (Qwen3-TTS's):
    /// the byte-level BPE of `vocab.json` and `merges.txt` (no unknown token,
    /// no byte fallback), an NFC normalizer, Qwen's `Split`
    /// ([`QWEN2_SPLIT_PATTERN`], isolated) then a `ByteLevel` pre-tokenizer
    /// without its own regex or a prefix space, a `ByteLevel` decoder; then
    /// `tokenizer_config.json`'s added tokens, each at its id.
    ///
    /// The files are read by the `tokenizers` crate's own BPE reader.
    ///
    /// # Errors
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed)
    /// when a file cannot be read or does not parse; as
    /// [`from_json_with_config`](Self::from_json_with_config) for the added
    /// tokens.
    pub fn from_qwen2_files(
        vocab_json: &Path,
        merges_txt: &Path,
        tokenizer_config_json: &Path,
    ) -> BunsenResult<Self> {
        use tokenizers::{
            decoders::byte_level::ByteLevel as ByteLevelDecoder,
            models::bpe::BPE,
            normalizers::unicode::NFC,
            pre_tokenizers::{
                byte_level::ByteLevel,
                sequence::Sequence,
                split::{
                    Split,
                    SplitPattern,
                },
            },
        };

        let path = |p: &Path| {
            p.to_str().map(str::to_owned).ok_or_else(|| {
                BunsenError::malformed(format!("a path that is not UTF-8: {}", p.display()))
            })
        };
        let bpe = BPE::from_file(&path(vocab_json)?, &path(merges_txt)?)
            .build()
            .map_err(TokenizersError::from)
            .or_category(
                BunsenErrorCategory::Malformed,
                "a vocab.json and merges.txt",
            )
            .map_err(|e| e.context(vocab_json.display()))?;
        let split = Split::new(
            SplitPattern::Regex(QWEN2_SPLIT_PATTERN.into()),
            tokenizers::SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(TokenizersError::from)
        .or_category(
            BunsenErrorCategory::Invariant,
            "Qwen's split pattern does not compile",
        )?;
        let byte_level = ByteLevel::new(false, false, false);
        let mut tokenizer = tokenizers::Tokenizer::new(bpe);
        tokenizer
            .with_normalizer(Some(NFC))
            .with_pre_tokenizer(Some(Sequence::new(vec![split.into(), byte_level.into()])))
            .with_decoder(Some(ByteLevelDecoder::new(false, false, false)));
        let config = std::fs::read_to_string(tokenizer_config_json)
            .map_err(sys_at("read", tokenizer_config_json))?;
        add_config_tokens(&mut tokenizer, &config)
            .map_err(|e| e.context(tokenizer_config_json.display()))?;
        Ok(Self::new(tokenizer))
    }

    fn new(tokenizer: tokenizers::Tokenizer) -> Self {
        let mut plain = tokenizer.clone();
        plain.set_encode_special_tokens(true);
        Self {
            tokenizer: Arc::new(tokenizer),
            plain: Arc::new(plain),
        }
    }

    fn encode_with(
        tokenizer: &tokenizers::Tokenizer,
        text: &str,
    ) -> BunsenResult<Vec<i64>> {
        Self::encode_specials(tokenizer, text, false)
    }

    /// `text`'s ids under `tokenizer`, inside its post-processor's special
    /// tokens when `specials`.
    fn encode_specials(
        tokenizer: &tokenizers::Tokenizer,
        text: &str,
        specials: bool,
    ) -> BunsenResult<Vec<i64>> {
        let encoding = tokenizer
            .encode(text, specials)
            .map_err(TokenizersError::from)
            .or_category(
                BunsenErrorCategory::Malformed,
                "text the tokenizer cannot encode",
            )?;
        Ok(encoding.get_ids().iter().map(|&id| i64::from(id)).collect())
    }
}

/// Qwen's pre-tokenizer split, `transformers`' `Qwen2Tokenizer`'s
/// `PRETOKENIZE_REGEX`: contractions, letter runs (one leading
/// non-letter), single digits, punctuation runs, line breaks, other space.
pub const QWEN2_SPLIT_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Refuses a `tokenizer.json` whose added tokens did not load at their ids:
/// the `tokenizers` crate gives them ids in order after the model's
/// vocabulary, whatever the file says, so a file with gaps would load
/// shifted.
fn check_added_ids(
    tokenizer: &tokenizers::Tokenizer,
    tokenizer_json: &str,
) -> BunsenResult<()> {
    #[derive(serde::Deserialize)]
    struct Added {
        id: u32,
        content: String,
    }
    #[derive(serde::Deserialize)]
    struct File {
        #[serde(default)]
        added_tokens: Vec<Added>,
    }
    let file: File = serde_json::from_str(tokenizer_json)
        .or_category(BunsenErrorCategory::Malformed, "a tokenizer.json")?;
    for token in file.added_tokens {
        let got = tokenizer.token_to_id(&token.content);
        if got != Some(token.id) {
            return Err(BunsenError::unsupported(format!(
                "tokenizer.json's added token {} (`{}`) loads at id {got:?}: its added tokens \
                 must follow the vocabulary without gaps",
                token.id, token.content
            )));
        }
    }
    Ok(())
}

/// Adds the added tokens of `config_json`, a `tokenizer_config.json`, that
/// `tokenizer` lacks, in id order, each at its id.
/// The `tokenizer_class`es whose backend `transformers` rebuilds as
/// [`llama_backend`] does: its `LlamaTokenizer`, and its alias.
const LLAMA_TOKENIZER_CLASSES: [&str; 2] = ["LlamaTokenizer", "LlamaTokenizerFast"];

/// Rebuilds `tokenizer`'s text pipeline as `transformers` 5's
/// `LlamaTokenizer` builds its backend, when `config` (a
/// `tokenizer_config.json`) names that class: no normalizer; a `Metaspace`
/// pre-tokenizer (`▁` for a space, not split), prepending `▁` `first` (the
/// default, `legacy: false`), `always` (`legacy: true`), or `never`
/// (`add_prefix_space: false`); and a decoder of `▁` to a space, byte
/// fallback, fusing, and one leading space stripped unless
/// `add_prefix_space` is false. The model (the vocabulary, the merges, the
/// byte fallback) is the file's. Any other class leaves `tokenizer` as it
/// is.
///
/// # Errors
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed)
/// when `legacy` or `add_prefix_space` is present and not a boolean.
fn llama_backend(
    tokenizer: &mut tokenizers::Tokenizer,
    config: &Value,
) -> BunsenResult<()> {
    use tokenizers::{
        DecoderWrapper,
        NormalizerWrapper,
        decoders::{
            byte_fallback::ByteFallback,
            fuse::Fuse,
            sequence::Sequence,
            strip::Strip,
        },
        normalizers::replace::Replace,
        pre_tokenizers::metaspace::{
            Metaspace,
            PrependScheme,
        },
    };

    let class = config.get("tokenizer_class").and_then(Value::as_str);
    if !class.is_some_and(|c| LLAMA_TOKENIZER_CLASSES.contains(&c)) {
        return Ok(());
    }
    let flag = |key: &str, default: bool| match config.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v.as_bool().ok_or_else(|| {
            BunsenError::malformed(format!(
                "a tokenizer_config.json whose `{key}` is not a boolean"
            ))
        }),
    };
    let add_prefix_space = flag("add_prefix_space", true)?;
    let legacy = flag("legacy", false)?;
    let scheme = match (add_prefix_space, legacy) {
        (false, _) => PrependScheme::Never,
        (true, false) => PrependScheme::First,
        (true, true) => PrependScheme::Always,
    };
    let replace = Replace::new("▁", " ")
        .map_err(TokenizersError::from)
        .or_category(
            BunsenErrorCategory::Invariant,
            "the Llama decoder's replace pattern does not compile",
        )?;
    let mut decoders: Vec<DecoderWrapper> = vec![
        replace.into(),
        ByteFallback::new().into(),
        Fuse::new().into(),
    ];
    if add_prefix_space {
        decoders.push(Strip::new(' ', 1, 0).into());
    }
    tokenizer
        .with_normalizer(None::<NormalizerWrapper>)
        .with_pre_tokenizer(Some(Metaspace::new('▁', scheme, false)))
        .with_decoder(Some(Sequence::new(decoders)));
    Ok(())
}

fn add_config_tokens(
    tokenizer: &mut tokenizers::Tokenizer,
    config_json: &str,
) -> BunsenResult<()> {
    let config: Value = serde_json::from_str(config_json)
        .or_category(BunsenErrorCategory::Malformed, "a tokenizer_config.json")?;
    let Some(decoder) = config
        .get("added_tokens_decoder")
        .and_then(Value::as_object)
    else {
        return Ok(());
    };
    let mut missing: BTreeMap<u32, tokenizers::AddedToken> = BTreeMap::new();
    for (id, token) in decoder {
        let id: u32 = id
            .parse()
            .or_category_with(BunsenErrorCategory::Malformed, || {
                format!("an added token id `{id}`")
            })?;
        let content = token
            .get("content")
            .and_then(Value::as_str)
            .ok_or_else(|| BunsenError::malformed(format!("added token {id}'s content")))?;
        match tokenizer.id_to_token(id) {
            Some(known) if known == content => continue,
            Some(known) => {
                return Err(BunsenError::malformed(format!(
                    "added token {id} is `{content}` in tokenizer_config.json and `{known}` in \
                     tokenizer.json"
                )));
            }
            None => {}
        }
        let flag = |key: &str| token.get(key).and_then(Value::as_bool);
        let special = flag("special").unwrap_or(false);
        let added = tokenizers::AddedToken::from(content, special)
            .single_word(flag("single_word").unwrap_or(false))
            .lstrip(flag("lstrip").unwrap_or(false))
            .rstrip(flag("rstrip").unwrap_or(false))
            .normalized(flag("normalized").unwrap_or(!special));
        missing.insert(id, added);
    }
    for (id, token) in missing {
        let content = token.content.clone();
        if token.special {
            tokenizer.add_special_tokens(&[token]);
        } else {
            tokenizer.add_tokens(&[token]);
        }
        let got = tokenizer.token_to_id(&content);
        if got != Some(id) {
            return Err(BunsenError::unsupported(format!(
                "tokenizer_config.json's added token {id} (`{content}`), which tokenizer.json \
                 lacks, takes id {got:?}, not its own"
            )));
        }
    }
    Ok(())
}

impl Detokenizer for BunsenTokenizer {
    fn detokenize(
        &self,
        ids: &[i64],
    ) -> BunsenResult<String> {
        let ids = ids
            .iter()
            .map(|&id| {
                if self.contains(id) {
                    Ok(id as u32)
                } else {
                    Err(BunsenError::malformed(format!(
                        "token id {id} is outside the vocabulary"
                    )))
                }
            })
            .collect::<BunsenResult<Vec<u32>>>()?;
        self.tokenizer
            .decode(&ids, false)
            .map_err(TokenizersError::from)
            .or_category(
                BunsenErrorCategory::Malformed,
                "ids the tokenizer cannot decode",
            )
    }
}

impl Tokenizer for BunsenTokenizer {
    fn encode(
        &self,
        text: &str,
    ) -> BunsenResult<Vec<i64>> {
        Self::encode_with(&self.tokenizer, text)
    }

    fn encode_plain(
        &self,
        text: &str,
    ) -> BunsenResult<Vec<i64>> {
        Self::encode_with(&self.plain, text)
    }

    /// `tokenizer.json`'s post-processor's special tokens around
    /// [`encode`](Tokenizer::encode)'s ids: Llama's BOS, none for a
    /// post-processor that adds none.
    fn encode_document(
        &self,
        text: &str,
    ) -> BunsenResult<Vec<i64>> {
        Self::encode_specials(&self.tokenizer, text, true)
    }

    fn token_id(
        &self,
        content: &str,
    ) -> Option<i64> {
        self.tokenizer.token_to_id(content).map(i64::from)
    }

    fn contains(
        &self,
        id: i64,
    ) -> bool {
        u32::try_from(id).is_ok_and(|id| self.tokenizer.id_to_token(id).is_some())
    }

    fn len(&self) -> usize {
        self.tokenizer.get_vocab_size(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        kits::support::tokens::testing::{
            toy_byte_level_json,
            toy_llama2_json,
            toy_sentencepiece_json,
        },
    };

    /// A document is the text inside the post-processor's special tokens:
    /// a BOS before it under a `TemplateProcessing` that adds one, nothing
    /// without one.
    #[test]
    fn test_encode_document() {
        let plain = BunsenTokenizer::from_json(&toy_llama2_json()).unwrap();
        assert_eq!(
            plain.encode_document("a").unwrap(),
            plain.encode("a").unwrap()
        );

        let mut json: Value = serde_json::from_str(&toy_llama2_json()).unwrap();
        json["post_processor"] = serde_json::json!({
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}},
                       {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [{"Sequence": {"id": "A", "type_id": 0}},
                     {"Sequence": {"id": "B", "type_id": 1}}],
            "special_tokens": {"<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}}
        });
        let bos = BunsenTokenizer::from_json(&json.to_string()).unwrap();
        let ids = bos.encode("a").unwrap();
        assert_eq!(bos.encode_document("a").unwrap(), [&[1][..], &ids].concat());
    }

    /// A `Qwen2Tokenizer` checkpoint's slow files (the toy byte-level
    /// tokenizer's vocabulary and merges, and its added tokens in a
    /// `tokenizer_config.json`) build the tokenizer its `tokenizer.json`
    /// is: the same ids for text, specials and line breaks, and the same
    /// text back.
    #[test]
    fn test_qwen2_files_are_the_tokenizer_json() {
        let json: Value = serde_json::from_str(&toy_byte_level_json()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let write = |name: &str, contents: String| {
            let path = dir.path().join(name);
            std::fs::write(&path, contents).unwrap();
            path
        };
        let vocab = write("vocab.json", json["model"]["vocab"].to_string());
        let merges = write(
            "merges.txt",
            json["model"]["merges"]
                .as_array()
                .unwrap()
                .iter()
                .map(|m| format!("{}\n", m.as_str().unwrap()))
                .collect(),
        );
        let added: serde_json::Map<String, Value> = json["added_tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| (t["id"].to_string(), t.clone()))
            .collect();
        let config = write(
            "tokenizer_config.json",
            serde_json::json!({ "added_tokens_decoder": added }).to_string(),
        );

        let built = BunsenTokenizer::from_qwen2_files(&vocab, &merges, &config).unwrap();
        let expected = BunsenTokenizer::from_json(&toy_byte_level_json()).unwrap();
        assert_eq!(built.len(), expected.len());
        for text in [
            "<|im_start|>assistant\nhello world<|im_end|>\n",
            "\n\nhello  w",
            "héllo, wörld! 123",
        ] {
            let ids = built.encode(text).unwrap();
            assert_eq!(ids, expected.encode(text).unwrap(), "{text:?}");
            assert_eq!(built.detokenize(&ids).unwrap(), text);
        }
        assert_eq!(built.token_id("<|im_end|>"), Some(301));

        let missing = dir.path().join("nothing.json");
        ErrorMatcher::malformed().assert_err(&BunsenTokenizer::from_qwen2_files(
            &missing, &merges, &config,
        ));
    }

    /// Special tokens' spellings are tokens in a rendered prompt and text
    /// under `encode_plain`; a character the vocabulary lacks falls back to
    /// its bytes, which decode back to it, joined.
    #[test]
    fn test_sentencepiece() {
        let tok = BunsenTokenizer::from_json(&toy_sentencepiece_json()).unwrap();
        let start = tok.token_id("<start_of_turn>").unwrap();
        let end = tok.token_id("<end_of_turn>").unwrap();
        assert_eq!(tok.len(), end as usize + 1);
        assert!(tok.contains(end) && !tok.contains(end + 1) && !tok.contains(-1));

        let ids = tok.encode("<start_of_turn>user hi<end_of_turn>").unwrap();
        assert_eq!(ids.first(), Some(&start));
        assert_eq!(ids.last(), Some(&end));
        assert_eq!(
            tok.detokenize(&ids).unwrap(),
            "<start_of_turn>user hi<end_of_turn>"
        );
        let plain = tok.encode_plain("<end_of_turn>").unwrap();
        assert!(!plain.contains(&end), "spelled out: {plain:?}");

        // `é` is no piece: its two UTF-8 bytes, joined on decode.
        let ids = tok.encode("hé").unwrap();
        assert!(ids.len() >= 3, "{ids:?}");
        assert_eq!(tok.detokenize(&ids).unwrap(), "hé");
        ErrorMatcher::malformed().assert_err(&tok.detokenize(&[end + 7]));
    }

    /// A `LlamaTokenizer`'s config rebuilds the pipeline as `transformers`
    /// does: text already opening with a space gets no second `▁` (`" a"` is
    /// `▁a`, 6, not `▁▁ a`, 4 5, as the file's own normalizer writes it), and
    /// decoding strips the one leading space. `add_prefix_space: false`
    /// prepends nothing; another class leaves the file's pipeline; a flag that
    /// is not a boolean is refused. The ids are Python `tokenizers`' with
    /// `transformers`' backend.
    #[test]
    fn test_llama_tokenizer_backend() {
        let file = toy_llama2_json();
        let config = |extra: &str| format!(r#"{{"tokenizer_class": "LlamaTokenizer"{extra}}}"#);
        let as_file = BunsenTokenizer::from_json(&file).unwrap();
        assert_eq!(as_file.encode(" a").unwrap(), [4, 5]);
        let llama = BunsenTokenizer::from_json_with_config(&file, Some(&config(""))).unwrap();
        assert_eq!(llama.encode(" a").unwrap(), [6]);
        assert_eq!(llama.encode("a").unwrap(), [6]);
        assert_eq!(llama.encode("  a b").unwrap(), [4, 5, 3, 7]);
        assert_eq!(llama.detokenize(&[4, 5, 3, 7]).unwrap(), " a b");
        let legacy =
            BunsenTokenizer::from_json_with_config(&file, Some(&config(r#", "legacy": true"#)))
                .unwrap();
        assert_eq!(legacy.encode(" a").unwrap(), [6]);
        let bare = BunsenTokenizer::from_json_with_config(
            &file,
            Some(&config(r#", "add_prefix_space": false"#)),
        )
        .unwrap();
        assert_eq!(bare.encode("a").unwrap(), [5]);
        let other = BunsenTokenizer::from_json_with_config(
            &file,
            Some(r#"{"tokenizer_class": "PreTrainedTokenizerFast"}"#),
        )
        .unwrap();
        assert_eq!(other.encode(" a").unwrap(), [4, 5]);
        ErrorMatcher::malformed().assert_err(&BunsenTokenizer::from_json_with_config(
            &file,
            Some(&config(r#", "legacy": "no""#)),
        ));
    }

    /// A `tokenizer_config.json`'s added tokens that the `tokenizer.json`
    /// lacks are added at their ids and matched in text; the ones it has are
    /// left as they are.
    #[test]
    fn test_config_tokens() {
        let json = toy_sentencepiece_json();
        let n = BunsenTokenizer::from_json(&json).unwrap().len() as i64;
        let config = |tokens: &[(i64, &str, bool)]| {
            let decoder: serde_json::Map<String, Value> = tokens
                .iter()
                .map(|&(id, content, special)| {
                    (
                        id.to_string(),
                        serde_json::json!({
                            "content": content, "lstrip": false, "normalized": false,
                            "rstrip": false, "single_word": false, "special": special
                        }),
                    )
                })
                .collect();
            serde_json::json!({ "added_tokens_decoder": decoder }).to_string()
        };

        let tok = BunsenTokenizer::from_json_with_config(
            &json,
            Some(&config(&[
                (n - 1, "<end_of_turn>", true),
                (n, "<think>", false),
                (n + 1, "</think>", false),
            ])),
        )
        .unwrap();
        assert_eq!(tok.len(), n as usize + 2);
        assert_eq!(tok.token_id("<think>"), Some(n));
        assert_eq!(tok.token_id("</think>"), Some(n + 1));
        let ids = tok.encode("<think>hi</think>").unwrap();
        assert_eq!(ids.first(), Some(&n));
        assert_eq!(ids.last(), Some(&(n + 1)));
        assert_eq!(tok.detokenize(&ids).unwrap(), "<think>hi</think>");

        // A config with no added tokens changes nothing.
        let tok = BunsenTokenizer::from_json_with_config(&json, Some("{}")).unwrap();
        assert_eq!(tok.len(), n as usize);

        // A tokenizer.json whose added tokens leave a gap after the
        // vocabulary would load them shifted.
        let gap = toy_byte_level_json().replace("\"id\":300", "\"id\":304");
        assert!(gap.contains("\"id\":304"));
        let gap = gap.replace("\"id\":301", "\"id\":305");
        ErrorMatcher::unsupported()
            .message_contains("without gaps")
            .assert_err(&BunsenTokenizer::from_json(&gap));

        // An id the tokenizer.json spells otherwise, or one past the next
        // free id, is refused.
        ErrorMatcher::malformed().assert_err(&BunsenTokenizer::from_json_with_config(
            &json,
            Some(&config(&[(n - 1, "<other>", true)])),
        ));
        ErrorMatcher::unsupported().assert_err(&BunsenTokenizer::from_json_with_config(
            &json,
            Some(&config(&[(n + 1, "<think>", false)])),
        ));
    }

    /// A byte-level tokenizer, as Qwen3's is built: its config's added
    /// token counts and is matched, the merges apply, an added token's
    /// spelling is text to `encode_plain` when it is special, and the text
    /// between added tokens is NFC.
    #[test]
    fn test_byte_level() {
        let config =
            r#"{"added_tokens_decoder": {"302": {"content": "<think>", "special": false}}}"#;
        let tok: Arc<dyn Tokenizer> = Arc::new(
            BunsenTokenizer::from_json_with_config(&toy_byte_level_json(), Some(config)).unwrap(),
        );
        assert_eq!(tok.len(), 303);

        let ids = tok.encode("<|im_start|>hello world<|im_end|>").unwrap();
        assert_eq!(ids[0], 300);
        assert_eq!(ids[1], 259, "`hello` is one token");
        assert_eq!(*ids.last().unwrap(), 301);
        assert_eq!(
            tok.detokenize(&ids).unwrap(),
            "<|im_start|>hello world<|im_end|>"
        );
        assert!(tok.encode_plain("<|im_end|>").unwrap().len() > 1);

        assert_eq!(tok.token_id("<think>"), Some(302));
        assert_eq!(tok.encode("<think>").unwrap(), [302]);

        // `e` + combining acute is `é` (C3 A9) under NFC.
        assert_eq!(
            tok.encode("e\u{301}").unwrap(),
            tok.encode("\u{e9}").unwrap()
        );
        assert_eq!(tok.encode("e\u{301}").unwrap(), [0xC3, 0xA9]);
    }
}
