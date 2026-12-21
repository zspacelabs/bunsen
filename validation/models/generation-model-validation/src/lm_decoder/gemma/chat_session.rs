//! `bunsen_tool::language::chat`'s sessions against `transformers`' greedy chat
//! replies.

use std::sync::Arc;

use bunsen::support::testing::{
    DeviceMemoryGuard,
    performance_device,
};
use bunsen_tool::language::chat::{
    ChatModel,
    LmChat,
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
/// `transformers`' did: the end of a turn its presets probe.
fn check_row(row: &str) {
    let device = performance_device();
    let _memory = DeviceMemoryGuard::new(&device);
    let fixture = chat_replies_reference();
    let chat = Arc::new(ChatModel::new(
        LmChat::try_with_template(load_construct(row, &device)).unwrap(),
    ));
    assert_chat_sessions(
        row,
        &chat,
        &fixture[row],
        Some(SESSION_CONTEXT),
        NEAR_TIE,
        &device,
    );
}

chat_rows!(check_row);
