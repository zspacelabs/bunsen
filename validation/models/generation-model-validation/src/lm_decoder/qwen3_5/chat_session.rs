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

/// A greedy session, fed `transformers`' user turns under each session's
/// thinking switch, writes each of its replies ([`assert_chat_sessions`]):
/// the same prompt ids, the same reply ids, up to a near-tie, after which
/// the two conversations may part. A reply that stops before its budget
/// stops on a stop token, as `transformers`' did.
///
/// A turn's rendering drops the last reply's empty thinking, so it parts
/// from what the cache holds inside the last reply. The linear layers'
/// states cannot rewind there; they go back to their snapshot, taken where
/// the last prompt's user turn ended, so every turn after the first
/// prefills from there: less than its whole prompt.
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

session_rows!(check_row);
