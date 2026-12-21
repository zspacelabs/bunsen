//! `bunsen_tool::language::chat`'s sessions against `transformers`' greedy chat
//! replies.

use std::sync::Arc;

use bunsen::support::testing::{
    DeviceMemoryGuard,
    performance_device,
};
use bunsen_tool::language::chat::{
    ChatModel,
    ChatParts,
    ChatTemplate,
    LmChat,
    template_chat_parts,
};
use validation_support::{
    chat::{
        SESSION_CONTEXT,
        assert_chat_sessions,
    },
    lm::NEAR_TIE,
};

use super::*;

/// A greedy session, fed `transformers`' user turns, writes each of its
/// replies ([`assert_chat_sessions`]): the same prompt ids, the same reply
/// ids, up to a near-tie, after which the two conversations may part. Every
/// turn after the first prefills less than its whole prompt: the cache holds
/// the rest. A reply that stops before its budget stops on a stop token, as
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
    assert_chat_sessions(
        row,
        &chat,
        &fixture[row],
        Some(SESSION_CONTEXT),
        NEAR_TIE,
        &device,
    );
}

session_rows!(check_row);
