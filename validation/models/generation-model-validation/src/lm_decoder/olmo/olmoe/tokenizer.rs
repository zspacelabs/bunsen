//! bunsen's tokenizer (`BunsenTokenizer`) against `transformers`', each
//! release's.

use bunsen::kits::{
    language::generation::attention_lm::{
        TOKENIZER,
        TOKENIZER_CONFIG,
        pretrained::default_olmoe_factory,
    },
    support::tokens::{
        BunsenTokenizer,
        Detokenizer,
        Tokenizer,
    },
};
use validation_support::fetch_subset;

use super::*;

/// Every text encodes to `transformers`' ids under `row`'s tokenizer
/// (GPT-NeoX's byte-level BPE with Dolma's PII placeholders, through
/// `BunsenTokenizer`), and decodes to itself.
fn check_tokenizer(row: &str) {
    let fixture = tokenizer_reference();
    let cases = &fixture[row];
    let (_, pretrained) = default_olmoe_factory()
        .lookup(row)
        .unwrap_or_else(|e| panic!("{row}: {e}"));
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
    for case in cases {
        let ids = tok.encode(&case.text).unwrap();
        assert_eq!(ids, case.ids, "{row}: {:?}", case.text);
        assert_eq!(tok.detokenize(&ids).unwrap(), case.text, "{row}");
    }
    eprintln!("{row}: {} texts encode alike", cases.len());
}

tokenizer_rows!(check_tokenizer);
