//! `bunsen_tool::language::chat`'s sessions against `transformers`' greedy chat
//! replies.

use std::sync::Arc;

use bunsen::support::testing::{
    DeviceMemoryGuard,
    performance_device,
};
use bunsen_tool::language::chat::ChatModel;
use validation_support::{
    chat::{
        SESSION_CONTEXT,
        assert_chat_sessions,
    },
    lm::NEAR_TIE,
    row_tests,
};

use super::*;

/// A greedy session, fed `transformers`' user turns under each session's
/// thinking switch, writes each of its replies ([`assert_chat_sessions`]):
/// the same prompt ids, the same reply ids, up to a near-tie, after which
/// the two conversations may part. Every turn after the first prefills less
/// than its whole prompt: the cache holds the rest.
fn check_row(row: &str) {
    let device = performance_device();
    let _memory = DeviceMemoryGuard::new(&device);
    let fixture = chat_replies_reference();
    let chat = Arc::new(ChatModel::try_with_template(load_construct(row, &device)).unwrap());
    assert_chat_sessions(
        row,
        &chat,
        &fixture[row],
        Some(SESSION_CONTEXT),
        NEAR_TIE,
        &device,
    );
}

row_tests!(check_row;
    qwen3_0_6b => "qwen3-0.6b",
    qwen3_4b_instruct_2507 => "qwen3-4b-instruct-2507",
);
