//! bunsen's tokenizer (`BunsenTokenizer`) against `transformers`'.

use bunsen::{
    data::resources::ResourceSet,
    kits::{
        language::generation::olmo::{
            TOKENIZER,
            TOKENIZER_CONFIG,
            pretrained::default_olmicro_factory,
        },
        support::tokens::{
            BunsenTokenizer,
            Detokenizer,
            Tokenizer,
        },
    },
};

use super::*;

/// Every text encodes to `transformers`' ids (the Olmo 3 tokenizer's
/// byte-level BPE, cl100k's split, and its added tokens, through
/// `BunsenTokenizer`), and decodes to itself; every row's `tokenizer.json`
/// is the one file.
#[test]
fn olmicro_275m_base() {
    let fixture = tokenizer_reference();
    let factory = default_olmicro_factory().expect("the olmo factory");
    let (_, pretrained) = factory
        .lookup(&fixture.row)
        .unwrap_or_else(|e| panic!("{}: {e}", fixture.row));
    let mut map = ResourceSet::new(pretrained.resource_set().name.clone());
    for key in [TOKENIZER, TOKENIZER_CONFIG] {
        map.insert(pretrained.resource_set().try_get(key).unwrap().clone());
    }
    let loaded = weights_cache().load(&map).unwrap();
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
