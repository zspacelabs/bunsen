//! `bunsen_tool::language::chat`'s chat template against `transformers`',
//! text only.

use std::path::PathBuf;

use bunsen::kits::{
    language::generation::mllama::pretrained::{
        TOKENIZER,
        TOKENIZER_CONFIG,
    },
    support::{
        construct::LmPolicy,
        model_config::{
            ChatTemplateSource,
            MessageContent,
        },
        tokens::{
            BunsenTokenizer,
            Tokenizer,
        },
    },
};
use bunsen_tool::language::chat::{
    ChatMessage,
    ChatTemplate,
};
use validation_support::{
    chat::MessageCase,
    fetch_subset,
    weights_cache,
};

use super::*;
use crate::lm_decoder::llama::{
    end_of_turn,
    now,
};

/// A row's tokenizer files from the weights cache, without its weights.
fn tokenizer_files(row: &str) -> (PathBuf, PathBuf) {
    let (_, pretrained) = default_mllama_factory()
        .lookup(row)
        .unwrap_or_else(|e| panic!("{row}: {e}"));
    let loaded = fetch_subset(
        &weights_cache(),
        &pretrained.resource_set(),
        &[TOKENIZER, TOKENIZER_CONFIG],
    );
    (
        loaded.try_path(TOKENIZER).unwrap().to_path_buf(),
        loaded.try_path(TOKENIZER_CONFIG).unwrap().to_path_buf(),
    )
}

/// Every conversation renders, at [`now`], to `transformers`' text, which
/// encodes to its ids: its user and assistant turns' content as parts, as
/// the row's presets say, and a system turn's a string, whose text lands in
/// the system header as text; the row's template is its
/// `tokenizer_config.json`'s, and its stop tokens include the end of a turn
/// ([`end_of_turn`]).
fn check_row(row: &str) {
    let fixture = &chat_reference()[row];
    let (tokenizer, config) = tokenizer_files(row);
    let tok = BunsenTokenizer::from_files(&tokenizer, Some(&config)).unwrap();
    let generation = default_mllama_factory()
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
    assert_eq!(generation.message_content, MessageContent::Parts, "{row}");
    let template = ChatTemplate::from_file(&config)
        .unwrap()
        .with_message_content(generation.message_content)
        .with_now(now());
    let mut systems = 0;
    for case in &fixture.templates {
        let messages: Vec<ChatMessage> = case
            .messages
            .iter()
            .map(MessageCase::chat_message)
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
        if let Some(system) = messages.first().filter(|m| m.role == "system") {
            let header = format!("\n\n{}<|eot_id|>", system.content.trim());
            assert!(text.contains(&header), "{what}: {text:?}");
            systems += 1;
        }
    }
    assert!(systems > 0, "{row}: a system turn among the conversations");
    eprintln!(
        "{row}: {} renders alike, {systems} with a system turn",
        fixture.templates.len()
    );
}

mllama_chat_rows!(check_row);
