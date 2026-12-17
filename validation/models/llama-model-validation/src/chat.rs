//! bunsen's tokenizer (`BunsenTokenizer`) and `bunsen_tool::language::chat`'s
//! chat template against `transformers`'.

use std::path::PathBuf;

use bunsen::{
    data::resources::ResourceSet,
    kits::{
        language::generation::llama::{
            TOKENIZER,
            TOKENIZER_CONFIG,
            pretrained::default_llama_factory,
        },
        support::{
            construct::LmPolicy,
            model_config::{
                ChatTemplateSource,
                MessageContent,
            },
            tokens::{
                BunsenTokenizer,
                Detokenizer,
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
    let (_, pretrained) = default_llama_factory()
        .expect("the llama factory")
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

/// Every text encodes to `transformers`' ids and decodes to its text as
/// `transformers` decodes them;
/// every conversation renders, at [`now`], to `transformers`' text, which
/// encodes to its ids, its content as text or as parts as the row's presets
/// say; the row's template is its `tokenizer_config.json`'s; and its stop
/// tokens include the end of a turn ([`end_of_turn`]).
fn check_row(row: &str) {
    let fixture = &chat_reference()[row];
    let (tokenizer, config) = tokenizer_files(row);
    let tok = BunsenTokenizer::from_files(&tokenizer, Some(&config)).unwrap();
    let generation = default_llama_factory()
        .unwrap()
        .resolve_presets(row, &LmPolicy::default())
        .unwrap()
        .config
        .generation;
    let end_of_turn = end_of_turn(row);
    let end = tok
        .token_id(end_of_turn)
        .expect("the tokenizer spells a turn's end");
    assert!(
        generation.stop_ids.contains(&end),
        "{row}: stops {:?} lack {end_of_turn} ({end})",
        generation.stop_ids
    );
    assert_eq!(
        generation.chat_template,
        Some(ChatTemplateSource::File {
            file: TOKENIZER_CONFIG.to_string()
        }),
        "{row}"
    );
    assert_eq!(
        generation.message_content,
        if fixture.content_parts {
            MessageContent::Parts
        } else {
            MessageContent::Text
        },
        "{row}: the presets read content as the template did"
    );
    for case in &fixture.encode {
        let ids = tok.encode(&case.text).unwrap();
        assert_eq!(ids, case.ids, "{row}: {:?}", case.text);
        assert_eq!(
            tok.detokenize(&ids).unwrap(),
            case.decoded,
            "{row}: {:?}",
            case.text
        );
    }
    let template = ChatTemplate::from_file(&config)
        .unwrap()
        .with_message_content(generation.message_content)
        .with_now(now());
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
    eprintln!(
        "{row}: {} texts encode alike, {} renders alike",
        fixture.encode.len(),
        fixture.templates.len()
    );
}

#[test]
fn llama_3_2_1b_instruct() {
    check_row("llama-3.2-1b-instruct");
}

#[test]
fn llama_guard_3_1b() {
    check_row("llama-guard-3-1b");
}

#[test]
fn llama_3_8b_instruct() {
    check_row("llama-3-8b-instruct");
}

#[test]
fn llama_3_1_8b_instruct() {
    check_row("llama-3.1-8b-instruct");
}

#[test]
fn llama_guard_3_8b() {
    check_row("llama-guard-3-8b");
}

#[test]
fn llama_2_7b_chat() {
    check_row("llama-2-7b-chat");
}
