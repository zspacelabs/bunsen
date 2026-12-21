//! bunsen's Llama 3.2 Vision held in bf16 on CUDA, against `transformers`'
//! bf16 decode and chat replies.
//!
//! `vision_bf16::` holds the decode of each Vision row
//! (`testdata/mllama/mllama/transformers_vision.json`): its image processed
//! by bunsen, and `transformers`' prompt decoded through the driver's path
//! ([`vision_decode`]), its prefill's logits within twice `transformers`' own
//! bf16 error from float32 (at least 0.5) of its bf16 ones, and each step its
//! token but a bf16 near-tie.
//!
//! `chat_session_bf16::` holds a text-only chat session of each chat row
//! (`testdata/mllama/mllama/chat_replies.json`) to `transformers`' bf16
//! greedy replies, turn by turn ([`assert_chat_sessions`], up to a bf16
//! near-tie).
//!
//! The device is CUDA's, its default float f32; the weights load in bf16
//! under [`LoadPolicy::performance`]. Needs `checkpoints`, `gpu-tests` and
//! `cuda`.
#![cfg(all(feature = "checkpoints", feature = "gpu-tests", feature = "cuda"))]

use std::sync::Arc;

use bunsen::{
    data::formats::LoadPolicy,
    ops::transformers::attention::KVCacheStorage,
    support::testing::DeviceMemoryGuard,
};
use bunsen_tool::language::chat::{
    ChatModel,
    ChatParts,
    ChatTemplate,
    LmChat,
    template_chat_parts,
};
use burn::{
    prelude::*,
    tensor::DType,
};
use generation_model_validation::{
    lm_decoder::llama::now,
    mllama::mllama::{
        chat_replies_reference,
        load_vision_construct,
        transformers_vision_reference,
        vision_decode,
    },
    mllama_chat_rows,
    mllama_vision_rows,
};
use validation_support::{
    chat::{
        SESSION_CONTEXT,
        assert_chat_sessions,
    },
    lm::{
        BF16_NEAR_TIE,
        assert_decode,
        bf16_logits_tolerance,
    },
};

/// The bf16 decode of a Vision row: its image processed by bunsen, and
/// `transformers`' prompt decoded through the KV cache, within twice its own
/// bf16 error (at least 0.5).
fn check_vision_row(row: &str) {
    let device = Device::cuda(0);
    let fixture = transformers_vision_reference();
    let record = &fixture[row];
    let own = record
        .bf16
        .f32_last_logits_max_abs
        .expect("bf16's own error");
    let bundle = load_vision_construct(row, &device, LoadPolicy::performance());
    assert_eq!(
        bundle.model.language_model.float_dtype(),
        DType::BF16,
        "{row}: performance() keeps bf16 where CUDA accelerates it"
    );
    let steps = vision_decode(
        &bundle,
        record,
        &record.bf16.ids[..record.bf16.ids.len() - 1],
        KVCacheStorage::Auto,
        &device,
    );
    assert_decode(
        &format!("{row} bf16 (transformers' own bf16 error {own:.3})"),
        &record.bf16,
        &steps,
        bf16_logits_tolerance(own),
        BF16_NEAR_TIE,
    );
}

mod vision_bf16 {
    use super::*;

    mllama_vision_rows!(check_vision_row);
}

/// A greedy text-only session in bf16, fed `transformers`' user turns,
/// writes each of its replies ([`assert_chat_sessions`]): the same prompt
/// length, the same reply ids, up to a bf16 near-tie ([`BF16_NEAR_TIE`]),
/// after which the two conversations may part. The second turn prefills less
/// than its whole prompt: the cache holds the rest. A reply that stops
/// before its budget stops on a stop token, as `transformers`' did. The
/// template renders at [`now`], as `transformers`' did, its content as parts
/// as the row's presets say.
fn check_session_row(row: &str) {
    let device = Device::cuda(0);
    let _memory = DeviceMemoryGuard::new(&device);
    let fixture = chat_replies_reference();
    let bundle = load_vision_construct(row, &device, LoadPolicy::performance());
    assert_eq!(
        bundle.model.language_model.float_dtype(),
        DType::BF16,
        "{row}: performance() keeps bf16 where CUDA accelerates it"
    );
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
        BF16_NEAR_TIE,
        &device,
    );
}

mod chat_session_bf16 {
    use super::*;

    mllama_chat_rows!(check_session_row);
}
