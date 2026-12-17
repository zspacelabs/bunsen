//! bunsen's tokenizer (`BunsenTokenizer`) against `transformers`', each
//! release's.

use bunsen::{
    data::resources::ResourceSet,
    kits::{
        language::generation::olmo::{
            TOKENIZER,
            TOKENIZER_CONFIG,
            pretrained::default_olmoe_factory,
        },
        support::tokens::{
            BunsenTokenizer,
            Detokenizer,
            Tokenizer,
        },
    },
};

use super::*;

/// Every text encodes to `transformers`' ids under `row`'s tokenizer
/// (GPT-NeoX's byte-level BPE with Dolma's PII placeholders, through
/// `BunsenTokenizer`), and decodes to itself.
fn check_tokenizer(row: &str) {
    let fixture = tokenizer_reference();
    let cases = &fixture[row];
    let (_, pretrained) = default_olmoe_factory()
        .expect("the OLMoE factory")
        .lookup(row)
        .unwrap_or_else(|e| panic!("{row}: {e}"));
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
    for case in cases {
        let ids = tok.encode(&case.text).unwrap();
        assert_eq!(ids, case.ids, "{row}: {:?}", case.text);
        assert_eq!(tok.detokenize(&ids).unwrap(), case.text, "{row}");
    }
    eprintln!("{row}: {} texts encode alike", cases.len());
}

#[test]
fn olmoe_1b_7b_0924() {
    check_tokenizer("olmoe-1b-7b-0924");
}

#[test]
fn olmoe_1b_7b_0125() {
    check_tokenizer("olmoe-1b-7b-0125");
}
