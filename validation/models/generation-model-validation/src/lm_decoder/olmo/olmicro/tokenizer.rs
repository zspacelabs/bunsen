//! bunsen's tokenizer (`BunsenTokenizer`) against `transformers`'.

use bunsen::kits::{
    language::generation::hybrid_lm::{
        TOKENIZER,
        TOKENIZER_CONFIG,
        pretrained::default_olmicro_factory,
    },
    support::tokens::{
        BunsenTokenizer,
        Detokenizer,
        Tokenizer,
    },
};
use validation_support::fetch_subset;

use super::*;

/// Every text encodes to `transformers`' ids (the Olmo 3 tokenizer's
/// byte-level BPE, cl100k's split, and its added tokens, through
/// `BunsenTokenizer`), and decodes to itself; every row's `tokenizer.json`
/// is the one file.
#[test]
fn olmicro_275m_base() {
    let fixture = tokenizer_reference();
    let factory = default_olmicro_factory();
    let (_, pretrained) = factory
        .lookup(&fixture.row)
        .unwrap_or_else(|e| panic!("{}: {e}", fixture.row));
    let loaded = fetch_subset(
        &weights_cache(),
        &pretrained.resource_set(),
        &[TOKENIZER, TOKENIZER_CONFIG],
    );
    let tok = BunsenTokenizer::from_files(
        loaded.try_path(TOKENIZER).unwrap(),
        Some(loaded.try_path(TOKENIZER_CONFIG).unwrap()),
    )
    .unwrap();
    for case in &fixture.encode {
        let ids = tok.encode(&case.text).unwrap();
        assert_eq!(ids, case.ids, "{:?}", case.text);
        assert_eq!(tok.detokenize(&ids).unwrap(), case.text);
    }
    let digest = |row: &str| {
        factory
            .lookup(row)
            .unwrap()
            .1
            .resource_set()
            .try_get(TOKENIZER)
            .unwrap()
            .sha256
            .clone()
    };
    for row in &ROWS[1..5] {
        assert_eq!(digest(row), digest(ROWS[0]), "{row}: the tokenizer");
    }
    eprintln!("{} texts encode alike", fixture.encode.len());
}
