//! Each release's chat template (Tulu's, 0924's and 0125's, which differ
//! in whitespace) as `bunsen_tool::language::chat` renders it, against
//! `transformers`' `apply_chat_template`.
//!
//! The tests run whatever the profile (their names hold no row's): they
//! fetch two rows' tokenizer files alone.

use std::path::PathBuf;

use bunsen::{
    data::resources::ResourceSet,
    kits::{
        language::generation::olmo::{
            TOKENIZER,
            TOKENIZER_CONFIG,
            pretrained::default_olmoe_factory,
        },
        support::{
            construct::LmPolicy,
            model_config::ChatTemplateSource,
            tokens::{
                BunsenTokenizer,
                Tokenizer,
            },
        },
    },
};
use bunsen_tool::language::chat::{
    ChatMessage,
    ChatTemplate,
};

use super::*;

/// A row's tokenizer files from the weights cache, without its weights.
fn tokenizer_files(row: &str) -> (PathBuf, PathBuf) {
    let (_, pretrained) = default_olmoe_factory()
        .expect("the OLMoE factory")
        .lookup(row)
        .unwrap_or_else(|e| panic!("{row}: {e}"));
    let mut map = ResourceSet::new(pretrained.resource_set().name.clone());
    for key in [TOKENIZER, TOKENIZER_CONFIG] {
        map.insert(pretrained.resource_set().try_get(key).unwrap().clone());
    }
    let loaded = weights_cache()
        .load(&map)
        .unwrap_or_else(|e| panic!("{row}: {e}"));
    (
        loaded.try_path(TOKENIZER).unwrap().to_path_buf(),
        loaded.try_path(TOKENIZER_CONFIG).unwrap().to_path_buf(),
    )
}

/// Every conversation renders to `transformers`' text, which encodes to its
/// ids; the row's template is its `tokenizer_config.json`'s, and it stops at
/// 50279, the end of a turn whichever name the release gives it.
fn check_template(row: &str) {
    let fixture = &chat_reference()[row];
    let (tokenizer, config) = tokenizer_files(row);
    let tok = BunsenTokenizer::from_files(&tokenizer, Some(&config)).unwrap();
    let generation = default_olmoe_factory()
        .unwrap()
        .resolve_presets(row, &LmPolicy::default())
        .unwrap()
        .config
        .generation;
    assert_eq!(generation.stop_ids, [50_279], "{row}");
    assert_eq!(
        generation.chat_template,
        Some(ChatTemplateSource::File {
            file: TOKENIZER_CONFIG.to_string()
        }),
        "{row}"
    );
    let template = ChatTemplate::from_file(&config).unwrap();
    for case in &fixture.templates {
        let messages: Vec<ChatMessage> = case
            .messages
            .iter()
            .map(|m| ChatMessage::new(m.role.clone(), m.content.clone()))
            .collect();
        let what = format!(
            "{row}: {} (generation prompt {})",
            case.name, case.add_generation_prompt
        );
        let text = template
            .render(&messages, case.add_generation_prompt, None)
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(text, case.text, "{what}");
        assert_eq!(tok.encode(&text).unwrap(), case.ids, "{what}");
    }
    eprintln!("{row}: {} renders alike", fixture.templates.len());
}

#[test]
fn template_0924() {
    check_template("olmoe-1b-7b-0924-instruct");
}

#[test]
fn template_0125() {
    check_template("olmoe-1b-7b-0125-instruct");
}
