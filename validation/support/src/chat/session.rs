//! A row's chat sessions held to the reference's greedy chat replies.

use std::sync::Arc;

use bunsen::support::testing::NamedBound;
use bunsen_tool::language::chat::{
    ChatModel,
    StopReason,
};
use burn::tensor::Device;

use super::SessionRecord;
use crate::lm::report_near_ties;

/// The positions a `transformers` crate's chat sessions hold: every recorded
/// conversation and a reply fit it.
pub const SESSION_CONTEXT: usize = 1024;

/// Replays each of `sessions` through `chat`, a session at a time on
/// `device`, each under its [`config`](SessionRecord::config) with a cache of
/// `context` positions, and holds every reply to the reference's: the same
/// prompt length, the same reply ids and text, up to a step that is a
/// near-tie (its margin under `near_tie`: [`NEAR_TIE`](crate::lm::NEAR_TIE) in
/// float32, [`BF16_NEAR_TIE`](crate::lm::BF16_NEAR_TIE) in bf16), after
/// which the two conversations may part and the session's remaining turns
/// are not compared; each turn's near-ties go into the tolerance report
/// ([`report_near_ties`]). The stream is the reply;
/// every turn after the first prefills less than its whole prompt (the cache
/// holds the rest); and a reply stops on a stop token exactly when the
/// reference's stopped before its budget. Reports each turn on stderr, under
/// `row`, the session's name and the turn.
///
/// # Panics
/// When a turn fails to send, or any of the above does not hold.
#[track_caller]
pub fn assert_chat_sessions(
    row: &str,
    chat: &Arc<ChatModel>,
    sessions: &[SessionRecord],
    context: Option<usize>,
    near_tie: NamedBound,
    device: &Device,
) {
    for session_record in sessions {
        let mut session = chat.session(session_record.config(context), device);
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
            let bound = near_tie.on(device);
            for (k, (&got, &want)) in reply.ids.iter().zip(&expected.ids).enumerate() {
                if got != want {
                    assert!(
                        expected.margins[k] < bound,
                        "{what}, step {k}: {got}, the reference {want} by {}",
                        expected.margins[k]
                    );
                    eprintln!("{what}: parts at a near-tie, step {k}");
                    report_near_ties(near_tie, k + 1, &[expected.margins[k]], device);
                    break 'turns;
                }
            }
            report_near_ties(
                near_tie,
                reply.ids.len().min(expected.ids.len()),
                &[],
                device,
            );
            assert_eq!(reply.ids, expected.ids, "{what}");
            assert_eq!(reply.text, expected.text, "{what}");
            let stopped = matches!(reply.stop, StopReason::StopToken(_));
            assert_eq!(
                stopped,
                expected.ids.len() < session_record.budget,
                "{what}"
            );
            eprintln!(
                "{what}: {} tokens agree, {} of {} prompt tokens prefilled: {:?}",
                reply.ids.len(),
                reply.prefilled_tokens,
                reply.prompt_tokens,
                reply.text
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use bunsen::{
        blocks::transformers::{
            attention::csa::QkNormPlacement,
            models::language_decoder::LmDecoderModel,
        },
        burner::module::ModuleInit,
        kits::{
            language::generation::attention_lm::{
                AttentionLmConstruct,
                AttentionLmContractConfig,
                TOKENIZER,
                TOKENIZER_CONFIG,
            },
            support::{
                construct::LmPolicy,
                model_config::{
                    ChatTemplateSource,
                    GenerationPolicy,
                },
                tokens::testing::toy_byte_level_json,
            },
        },
        support::testing::cpu_device,
    };

    use super::*;
    use crate::{
        chat::ReplyRecord,
        lm::NEAR_TIE,
    };

    /// A chat over an untrained toy Qwen3, with the toy tokenizer, a `ChatML`
    /// template, and a stop token of 301, its files in `dir`.
    fn toy_chat(dir: &std::path::Path) -> Arc<ChatModel> {
        let template = "{%- for m in messages %}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}";
        let device = cpu_device();
        let model: LmDecoderModel = AttentionLmContractConfig::new(310, 12, 2, 3, 1, 6, 20)
            .with_rope_theta(1_000_000.0)
            .with_tied_head(true)
            .with_qk_norm(Some(QkNormPlacement::BeforeRope))
            .init(&device);
        let policy = LmPolicy {
            generation: GenerationPolicy {
                stop_ids: vec![301],
                chat_template: Some(ChatTemplateSource::File {
                    file: TOKENIZER_CONFIG.to_string(),
                }),
                ..Default::default()
            },
        };
        let mut bundle = AttentionLmConstruct::new(model)
            .with_max_positions(Some(256))
            .with_policy(policy, Default::default());
        let files = [
            (TOKENIZER, "tokenizer.json", toy_byte_level_json()),
            (
                TOKENIZER_CONFIG,
                "tokenizer_config.json",
                serde_json::json!({ "chat_template": template }).to_string(),
            ),
        ];
        for (key, name, body) in files {
            let path = dir.join(name);
            std::fs::write(&path, body).unwrap();
            bundle = bundle.with_file(key, path);
        }
        Arc::new(ChatModel::try_with_template(Arc::new(bundle)).unwrap())
    }

    /// The toy's own two-turn session, as a record: each reply's prompt
    /// length, ids and text, every step's margin `margin`.
    fn own_session(
        chat: &Arc<ChatModel>,
        margin: f64,
    ) -> SessionRecord {
        let mut record = SessionRecord {
            name: "toy".into(),
            enable_thinking: None,
            budget: 4,
            replies: Vec::new(),
        };
        let mut session = chat.session(record.config(Some(128)), &cpu_device());
        for user in ["hello", "again"] {
            let reply = session.send(user, &mut |_| {}).unwrap();
            record.replies.push(ReplyRecord {
                user: user.into(),
                prompt_ids: vec![0; reply.prompt_tokens],
                margins: vec![margin; reply.ids.len()],
                ids: reply.ids,
                text: reply.text,
            });
        }
        record
    }

    /// A replay of the toy's own session holds; where a step parts from the
    /// record at a near-tie, the session's later turns go unchecked.
    #[test]
    fn test_assert_chat_sessions_holds_a_replay() {
        let dir = tempfile::tempdir().unwrap();
        let chat = toy_chat(dir.path());
        let sessions = [own_session(&chat, 0.0)];
        assert_chat_sessions("toy", &chat, &sessions, Some(128), NEAR_TIE, &cpu_device());
        let mut parted = own_session(&chat, 0.0);
        let first = &mut parted.replies[0].ids[0];
        *first = if *first == 309 { 308 } else { 309 };
        parted.replies[1].user = "a turn never sent".into();
        assert_chat_sessions("toy", &chat, &[parted], Some(128), NEAR_TIE, &cpu_device());
    }

    /// A reply that parts from the record where its margin is no near-tie
    /// fails.
    #[test]
    #[should_panic(expected = "toy toy, turn 0, step 0")]
    fn test_assert_chat_sessions_rejects_a_clear_step() {
        let dir = tempfile::tempdir().unwrap();
        let chat = toy_chat(dir.path());
        let mut session = own_session(&chat, 1.0);
        session.replies[0].ids[0] = 400;
        assert_chat_sessions("toy", &chat, &[session], Some(128), NEAR_TIE, &cpu_device());
    }

    /// A prompt that renders to another length than the reference's fails.
    #[test]
    #[should_panic(expected = "toy toy, turn 0")]
    fn test_assert_chat_sessions_rejects_a_prompt_length() {
        let dir = tempfile::tempdir().unwrap();
        let chat = toy_chat(dir.path());
        let mut session = own_session(&chat, 1.0);
        session.replies[0].prompt_ids.push(0);
        assert_chat_sessions("toy", &chat, &[session], Some(128), NEAR_TIE, &cpu_device());
    }
}
