//! `bunsen_tool::language::chat`'s sessions against `transformers`' greedy chat
//! replies.

use std::sync::Arc;

use bunsen::{
    kits::support::decoding::SearchConfig,
    support::testing::{
        DeviceMemoryGuard,
        performance_device,
    },
};
use bunsen_tool::language::chat::{
    ChatModel,
    ChatParts,
    ChatSessionConfig,
    ChatTemplate,
    LmChat,
    StopReason,
    template_chat_parts,
};

use super::*;

/// A greedy session, fed `transformers`' user turns, writes each of its
/// replies: the same prompt ids, the same reply ids, up to a step that is a
/// near-tie ([`NEAR_TIE`]), after which the two conversations may part and
/// the session's remaining turns are not compared. Every turn after the
/// first prefills less than its whole prompt: the cache holds the rest. A
/// reply that stops before its budget stops on a stop token, as
/// `transformers`' did: one its `generation_config.json` names. The
/// template renders at [`now`], as `transformers`' did, its content as the
/// row's presets say.
fn check_row(row: &str) {
    let device = performance_device();
    let _memory = DeviceMemoryGuard::new(&device);
    let fixture = chat_replies_reference();
    let bundle = load_construct(row, &device);
    let parts = template_chat_parts(bundle.as_ref()).unwrap();
    let template = ChatTemplate::from_file(bundle.tokenizer_config().unwrap())
        .unwrap()
        .with_message_content(parts.generation.message_content)
        .with_now(now());
    let parts = ChatParts {
        renderer: Arc::new(template),
        ..parts
    };
    let chat = Arc::new(ChatModel::new(LmChat::try_new(bundle, parts).unwrap()));

    for session_record in &fixture[row] {
        let config = ChatSessionConfig::new()
            .with_search(Some(SearchConfig::new()))
            .with_max_new_tokens(session_record.budget)
            .with_context(Some(1024));
        let mut session = chat.session(config, &device);
        'turns: for (turn, expected) in session_record.replies.iter().enumerate() {
            let what = format!("{row} {}, turn {turn}", session_record.name);
            let mut streamed = String::new();
            let reply = session
                .send(&expected.user, &mut |delta| streamed.push_str(delta))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(streamed, reply.text, "{what}: the stream is the reply");
            assert_eq!(reply.prompt_tokens, expected.prompt_ids.len(), "{what}");
            if turn > 0 {
                assert!(reply.prefilled_tokens < reply.prompt_tokens, "{what}");
            }
            for (k, (&got, &want)) in reply.ids.iter().zip(&expected.ids).enumerate() {
                if got != want {
                    assert!(
                        expected.margins[k] < NEAR_TIE,
                        "{what}, step {k}: {got}, transformers {want} by {}",
                        expected.margins[k]
                    );
                    eprintln!("{what}: parts at a near-tie, step {k}");
                    break 'turns;
                }
            }
            assert_eq!(reply.ids, expected.ids, "{what}");
            assert_eq!(reply.text, expected.text, "{what}");
            let stopped = matches!(reply.stop, StopReason::StopToken(_));
            assert_eq!(
                stopped,
                expected.ids.len() < session_record.budget,
                "{what}"
            );
            eprintln!(
                "{what}: {} tokens agree, {} of {} prompt tokens prefilled",
                reply.ids.len(),
                reply.prefilled_tokens,
                reply.prompt_tokens
            );
        }
    }
}

#[test]
#[serial_test::serial]
fn llama_3_2_1b_instruct() {
    check_row("llama-3.2-1b-instruct");
}

#[test]
#[serial_test::serial]
fn llama_guard_3_1b() {
    check_row("llama-guard-3-1b");
}
