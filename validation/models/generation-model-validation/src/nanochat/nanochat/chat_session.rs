//! `bunsen_tool::language::chat`'s nanochat sessions against upstream's greedy
//! chat replies.

use std::sync::Arc;

use bunsen::support::testing::{
    DeviceMemoryGuard,
    performance_device,
};
use bunsen_tool::language::chat::{
    ChatModel,
    LmChat,
    nanochat_chat_parts,
};
use validation_support::{
    chat::assert_chat_sessions,
    lm::NEAR_TIE,
    row_tests,
};

use super::*;

/// A greedy session, fed upstream's user turns, writes each of its replies
/// ([`assert_chat_sessions`]): the same prompt length, the same reply ids,
/// up to a near-tie, after which the two conversations may part. Every turn
/// after the first prefills less than its whole prompt: the cache holds the
/// rest, and a smeared model (the 2026 one) carries the token before the
/// cut. The cache holds the model's trained length.
fn check_row(row: &str) {
    let device = performance_device();
    let _memory = DeviceMemoryGuard::new(&device);
    let fixture = chat_replies_reference();
    let chat = Arc::new(ChatModel::new({
        let model = load_construct(row, &device);
        let parts = nanochat_chat_parts(model.as_ref()).unwrap();
        LmChat::try_new(model, parts).unwrap()
    }));
    assert_chat_sessions(row, &chat, &fixture[row], None, NEAR_TIE, &device);
}

row_tests!(check_row;
    nanochat_d20_rl => "nanochat-students/rl-d20",
    nanochat_d18_sft => "nitishpandey04/nanochat-d18-sft",
);
