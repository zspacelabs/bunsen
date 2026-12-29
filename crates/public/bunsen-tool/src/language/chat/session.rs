//! The chat driver: a loaded model and the conversations it holds.
use std::{
    ops::ControlFlow,
    sync::Arc,
    time::{
        Duration,
        Instant,
    },
};

use bunsen::{
    errors::{
        BunsenError,
        BunsenResult,
    },
    kits::{
        language::generation::driver::{
            CachedHistory,
            DynCachedLm,
            DynLmState,
            StopStrings,
            TextStream,
        },
        support::{
            decoding::{
                SearchConfig,
                decode_cached_observed,
            },
            model_config::GenerationPolicy,
        },
    },
    ops::transformers::attention::KVCacheStorage,
};
use burn::{
    config::Config,
    tensor::Device,
};

use crate::language::chat::{
    ChatMessage,
    LmChat,
    search_config,
};

/// The positions a session's cache holds when neither its config nor the
/// checkpoint says.
pub const DEFAULT_CONTEXT: usize = 8192;

/// A loaded checkpoint with what a conversation needs around it, its
/// [`LmChat`], of any kit's model: the shared, immutable half of a chat.
/// [`session`](Self::session) opens any number of [`ChatSession`]s over one.
#[derive(Debug)]
pub struct ChatModel {
    backend: LmChat,
}

impl ChatModel {
    /// A chat over a loaded `transformers` checkpoint, from the tokenizer,
    /// template and generation files it carries
    /// ([`LmChat::try_with_template`]).
    ///
    /// # Errors
    /// As [`LmChat::try_with_template`].
    pub fn try_with_template(model: Arc<dyn DynCachedLm>) -> BunsenResult<Self> {
        Ok(Self::new(LmChat::try_with_template(model)?))
    }

    /// A chat over `backend`.
    pub fn new(backend: LmChat) -> Self {
        Self { backend }
    }

    /// The checkpoint, and what reads and writes its ids.
    pub fn backend(&self) -> &LmChat {
        &self.backend
    }

    /// The checkpoint's generation defaults.
    pub fn generation(&self) -> &GenerationPolicy {
        self.backend.generation()
    }

    /// The float dtype the model's weights are held, and computed, in: the
    /// device's default when it loaded.
    pub fn float_dtype(&self) -> burn::tensor::DType {
        self.backend.float_dtype()
    }

    /// Opens a conversation under `config`, its cache on `device`.
    pub fn session(
        self: &Arc<Self>,
        config: ChatSessionConfig,
        device: &Device,
    ) -> ChatSession {
        let context = config
            .context
            .or(self.backend.trained_context())
            .unwrap_or(DEFAULT_CONTEXT);
        let state = self.backend.decode_state(context, config.storage, device);
        ChatSession {
            model: self.clone(),
            config,
            context,
            device: device.clone(),
            messages: Vec::new(),
            state,
            history: CachedHistory::new(),
        }
    }
}

/// How a [`ChatSession`] generates.
#[derive(Config, Debug)]
pub struct ChatSessionConfig {
    /// The most tokens one reply generates, its stop token included.
    #[config(default = 1024)]
    pub max_new_tokens: usize,

    /// Qwen3's thinking switch, as its chat template reads it; `None` leaves
    /// it to the template (Qwen3 thinks by default).
    #[config(default = "None")]
    pub enable_thinking: Option<bool>,

    /// The search; `None` is the checkpoint's generation defaults. Sessions
    /// decode one row, so a beam search is not one of them.
    #[config(default = "None")]
    pub search: Option<SearchConfig>,

    /// Text that ends a reply where it appears, beyond the stop tokens.
    #[config(default = "Vec::new()")]
    pub stop_strings: Vec<String>,

    /// The positions the session's cache holds: the whole conversation and
    /// a reply; `None` is the checkpoint's trained length, or
    /// [`DEFAULT_CONTEXT`].
    #[config(default = "None")]
    pub context: Option<usize>,

    /// How the cache stores its history.
    #[config(default = "KVCacheStorage::Auto")]
    pub storage: KVCacheStorage,
}

/// Why a reply ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// The model emitted this stop token.
    StopToken(i64),

    /// This stop string appeared.
    StopString(String),

    /// The reply reached `max_new_tokens`.
    Length,
}

/// One reply, and what it took.
#[derive(Clone, Debug, PartialEq)]
pub struct ChatReply {
    /// The reply, as the model wrote it (its thinking included), cut at a
    /// stop string.
    pub text: String,

    /// The ids generated, the stop token included when one ended them.
    pub ids: Vec<i64>,

    /// Why it ended.
    pub stop: StopReason,

    /// The rendered conversation's length, in tokens.
    pub prompt_tokens: usize,

    /// The tokens of it the turn ran through the model; the rest the cache
    /// already held.
    pub prefilled_tokens: usize,

    /// Time spent on the prefill.
    pub prefill_time: Duration,

    /// Time spent generating.
    pub decode_time: Duration,
}

impl ChatReply {
    /// The reply's thinking (what precedes `</think>`, without the
    /// `<think>` tag), and its answer: the text after it, or all of it.
    pub fn split_thinking(&self) -> (Option<&str>, &str) {
        match self.text.split_once("</think>") {
            Some((thinking, answer)) => (
                Some(
                    thinking
                        .trim_start()
                        .trim_start_matches("<think>")
                        .trim_matches('\n'),
                ),
                answer.trim_start_matches('\n'),
            ),
            None => (None, &self.text),
        }
    }
}

/// One conversation with a [`ChatModel`]: its messages, and the KV cache
/// that holds them.
///
/// Every turn renders the whole conversation through the template, but runs
/// only what the cache does not already hold through the model: the cache
/// is rewound to the prefix the rendering shares with what it holds
/// ([`CachedHistory`]), so a turn's prefill is its new messages, and
/// whatever of the last reply the template re-renders.
#[derive(Debug)]
pub struct ChatSession {
    model: Arc<ChatModel>,
    config: ChatSessionConfig,
    context: usize,
    device: Device,
    messages: Vec<ChatMessage>,
    state: DynLmState,
    history: CachedHistory,
}

impl ChatSession {
    /// The chat this session holds a conversation with.
    pub fn model(&self) -> &Arc<ChatModel> {
        &self.model
    }

    /// The conversation so far.
    pub fn messages(&self) -> &[ChatMessage] {
        &self.messages
    }

    /// The positions the cache holds.
    pub fn context(&self) -> usize {
        self.context
    }

    /// The session's config.
    pub fn config(&self) -> &ChatSessionConfig {
        &self.config
    }

    /// Adds a message without replying: a system prompt, say.
    pub fn push(
        &mut self,
        message: ChatMessage,
    ) {
        self.messages.push(message);
    }

    /// Adds a user message and generates the reply, calling `on_text` with
    /// each piece of it as it is decoded. The reply joins the conversation.
    ///
    /// # Errors
    /// [`Refused`](bunsen::errors::BunsenErrorCategory::Refused) when the
    /// conversation and a reply's budget do not fit the context; as the
    /// template and the tokenizer.
    pub fn send(
        &mut self,
        user: &str,
        on_text: &mut dyn FnMut(&str),
    ) -> BunsenResult<ChatReply> {
        self.messages.push(ChatMessage::user(user));
        let reply = self.generate(on_text);
        match reply {
            Ok(reply) => {
                self.messages
                    .push(ChatMessage::assistant(reply.text.clone()));
                Ok(reply)
            }
            Err(e) => {
                self.messages.pop();
                Err(e)
            }
        }
    }

    /// Generates the assistant's next turn from the conversation as it is.
    fn generate(
        &mut self,
        on_text: &mut dyn FnMut(&str),
    ) -> BunsenResult<ChatReply> {
        let chat = self.model.clone();
        let backend = &chat.backend;
        // The session's switch, else the checkpoint's policy: what its
        // presets set the template's `enable_thinking` to.
        let enable_thinking = self.config.enable_thinking.or_else(|| {
            backend
                .generation()
                .template_kwargs
                .get("enable_thinking")
                .and_then(serde_json::Value::as_bool)
        });
        let prompt = backend.render(&self.messages, enable_thinking)?;
        let budget = self.config.max_new_tokens;
        if prompt.len() + budget > self.context {
            return Err(BunsenError::refused(format!(
                "the conversation ({} tokens) and a reply ({budget}) overrun the context ({})",
                prompt.len(),
                self.context
            )));
        }

        let snapshot_at = backend.snapshot_point(&self.messages, enable_thinking)?;
        let start = Instant::now();
        let todo = backend
            .rewind(&mut self.history, &mut self.state, &prompt, &self.device)
            .to_vec();
        // A state that cannot rewind is kept at the end of the conversation
        // before the assistant's turn opens: the prefill stops there for a
        // snapshot, then goes on.
        let from = prompt.len() - todo.len();
        let first = match snapshot_at.filter(|&at| from <= at && at < prompt.len()) {
            Some(at) => {
                if at > from {
                    let _ = backend.prefill(&prompt[from..at], &mut self.state, &self.device);
                }
                backend.snapshot(&mut self.state);
                backend.prefill(&prompt[at..], &mut self.state, &self.device)
            }
            None => backend.prefill(&todo, &mut self.state, &self.device),
        };
        self.history.extend(&todo);
        let prefill_time = start.elapsed();

        let search = self
            .config
            .search
            .clone()
            .unwrap_or_else(|| search_config(backend.generation()));
        let stops = &backend.generation().stop_ids;
        let mut searcher = search.init_search(stops, stops[0]);
        let mut filters = backend.filters();
        filters.extend(search.sampling_filters());

        let start = Instant::now();
        let mut stream = TextStream::new(backend.detokenizer());
        let mut stop_strings = StopStrings::new(self.config.stop_strings.clone());
        let mut shown = String::new();
        let mut failed = None;
        let out = decode_cached_observed(
            backend.model(),
            &mut self.state,
            vec![Vec::new()],
            first,
            budget,
            searcher.as_mut(),
            &filters,
            &mut |tokens| {
                let Some(&id) = tokens[0].get(stream.ids().len()) else {
                    return ControlFlow::Continue(());
                };
                match stream.push(id) {
                    Ok(delta) => {
                        let safe = stop_strings.push(&delta);
                        on_text(&safe);
                        shown.push_str(&safe);
                    }
                    Err(e) => {
                        failed = Some(e);
                        return ControlFlow::Break(());
                    }
                }
                if stop_strings.stopped().is_some() {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            },
        );
        if let Some(e) = failed {
            return Err(e);
        }
        let candidate = out
            .into_iter()
            .next()
            .and_then(|group| group.into_iter().next())
            .expect("one row, one candidate");
        if stop_strings.stopped().is_none() {
            let tail = stop_strings.push(&stream.finish()?);
            let tail = tail + &stop_strings.finish();
            on_text(&tail);
            shown.push_str(&tail);
        }
        let decode_time = start.elapsed();

        // A stop token is chosen but never stepped; a reply cut by the
        // budget or a stop string leaves its last token unstepped too.
        let stepped = match candidate.stop {
            Some(_) => candidate.tokens.len(),
            None => candidate.tokens.len().saturating_sub(1),
        };
        self.history.extend(&candidate.tokens[..stepped]);

        let stop = match (stop_strings.stopped(), candidate.stop) {
            (Some(s), _) => StopReason::StopString(s.to_string()),
            (None, Some(id)) => StopReason::StopToken(id),
            (None, None) => StopReason::Length,
        };
        Ok(ChatReply {
            text: shown,
            ids: candidate.tokens_with_stop(),
            stop,
            prompt_tokens: prompt.len(),
            prefilled_tokens: todo.len(),
            prefill_time,
            decode_time,
        })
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
            language::generation::{
                attention_lm::{
                    AttentionLmConstruct,
                    AttentionLmContractConfig,
                    TOKENIZER,
                    TOKENIZER_CONFIG,
                },
                mllama::{
                    MllamaConstruct,
                    blocks::{
                        Mllama,
                        MllamaConfig,
                        MllamaVisionConfig,
                    },
                },
            },
            support::{
                construct::{
                    LmConstruct,
                    LmPolicy,
                },
                model_config::{
                    ChatTemplateSource,
                    MessageContent,
                },
                tokens::testing::toy_byte_level_json,
            },
        },
        support::testing::cpu_device,
    };

    use super::*;

    /// A chat over `construct`, an untrained toy, with the toy tokenizer,
    /// `template` (reading each message's content as `content` says) and
    /// greedy defaults, its files in `dir`.
    fn toy_chat_over<M>(
        construct: LmConstruct<M>,
        template: &str,
        content: MessageContent,
        dir: &std::path::Path,
    ) -> Arc<ChatModel>
    where
        LmConstruct<M>: DynCachedLm + 'static,
    {
        let files = [
            (TOKENIZER, "tokenizer.json", toy_byte_level_json()),
            (
                TOKENIZER_CONFIG,
                "tokenizer_config.json",
                serde_json::json!({ "chat_template": template }).to_string(),
            ),
        ];
        // Greedy, stopping at 301, the template its `tokenizer_config.json`'s:
        // what a `generation_config.json` of `{"eos_token_id": 301}` and the
        // `chat_template` probe find.
        let policy = LmPolicy {
            generation: GenerationPolicy {
                stop_ids: vec![301],
                chat_template: Some(ChatTemplateSource::File {
                    file: TOKENIZER_CONFIG.to_string(),
                }),
                message_content: content,
                ..Default::default()
            },
        };
        let mut bundle = construct
            .with_max_positions(Some(1024))
            .with_policy(policy, Default::default());
        for (key, name, body) in files {
            let path = dir.join(name);
            std::fs::write(&path, body).unwrap();
            bundle = bundle.with_file(key, path);
        }
        Arc::new(ChatModel::try_with_template(Arc::new(bundle)).unwrap())
    }

    /// A chat over an untrained toy Qwen3, with a `ChatML` template, its
    /// files in `dir` ([`toy_chat_over`]).
    fn toy_chat(dir: &std::path::Path) -> Arc<ChatModel> {
        let template = "{%- for m in messages %}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}";
        let device = cpu_device();
        let model: LmDecoderModel = AttentionLmContractConfig::new(310, 12, 2, 3, 1, 6, 20)
            .with_rope_theta(1_000_000.0)
            .with_tied_head(true)
            .with_qk_norm(Some(QkNormPlacement::BeforeRope))
            .init(&device);
        toy_chat_over(
            AttentionLmConstruct::new(model),
            template,
            MessageContent::Text,
            dir,
        )
    }

    /// A chat over an untrained toy Mllama (Llama 3.2 Vision), text only:
    /// cross-attention layers 1 and 3 of 5, the image token the first
    /// embedding row past the toy vocabulary, and a template shaped as the
    /// Vision Instruct model's, reading each message's content as parts; its
    /// files in `dir` ([`toy_chat_over`]).
    fn toy_mllama_chat(dir: &std::path::Path) -> Arc<ChatModel> {
        let template = "{%- for message in messages %}{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n' }}{%- for content in message['content'] %}{%- if content['type'] == 'image' %}{{- '<|image|>' }}{%- elif content['type'] == 'text' %}{{- content['text'] }}{%- endif %}{%- endfor %}{{- '<|eot_id|>' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}{%- endif %}";
        let device = cpu_device();
        let model: Mllama = MllamaConfig::new(
            MllamaVisionConfig::new(16, 2, 32, 4, 2, 28, 14, vec![1, 3]),
            AttentionLmContractConfig::new(310, 24, 5, 4, 2, 6, 48),
            vec![1, 3],
            310,
        )
        .init(&device);
        toy_chat_over(
            MllamaConstruct::new(model),
            template,
            MessageContent::Parts,
            dir,
        )
    }

    /// Two turns: each reply streams as it is decoded, joins the
    /// conversation, and the second turn prefills only what the cache does
    /// not hold.
    #[test]
    fn test_turns_stream_and_reuse_the_cache() {
        let dir = std::env::temp_dir().join(format!("bunsen-tool-chat-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let chat = toy_chat(&dir);
        let config = ChatSessionConfig::new().with_max_new_tokens(6);
        let mut session = chat.session(config, &cpu_device());
        assert_eq!(session.context(), 1024);

        let mut streamed = String::new();
        let first = session
            .send("hello", &mut |delta| streamed.push_str(delta))
            .unwrap();
        assert_eq!(streamed, first.text, "the deltas are the reply");
        assert_eq!(first.prefilled_tokens, first.prompt_tokens, "a cold cache");
        assert!(!first.ids.is_empty() && first.ids.len() <= 6);
        assert_eq!(session.messages().len(), 2);

        let second = session.send("again", &mut |_| {}).unwrap();
        assert!(
            second.prefilled_tokens < second.prompt_tokens,
            "{} of {} prefilled",
            second.prefilled_tokens,
            second.prompt_tokens
        );
        assert_eq!(session.messages().len(), 4);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A text-only chat with a Llama 3.2 Vision (`--family mllama`), as
    /// with the other families: two turns, each reply joining the
    /// conversation, the second prefilling only what the cache does not
    /// hold.
    #[test]
    fn test_a_mllama_chats_text_only() {
        let dir =
            std::env::temp_dir().join(format!("bunsen-tool-chat-mllama-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let chat = toy_mllama_chat(&dir);
        // The template reads the text part: a string would render no text.
        let backend = chat.backend();
        let prompt = backend.render(&[ChatMessage::user("hello")], None).unwrap();
        let text = backend.tokenizer().detokenize(&prompt).unwrap();
        assert!(
            text.contains("user<|end_header_id|>\n\nhello<|eot_id|>"),
            "{text}"
        );
        let config = ChatSessionConfig::new().with_max_new_tokens(6);
        let mut session = chat.session(config, &cpu_device());
        assert_eq!(session.context(), 1024);

        let first = session.send("hello", &mut |_| {}).unwrap();
        assert_eq!(first.prefilled_tokens, first.prompt_tokens, "a cold cache");
        assert!(!first.ids.is_empty() && first.ids.len() <= 6);
        let second = session.send("again", &mut |_| {}).unwrap();
        assert!(
            second.prefilled_tokens < second.prompt_tokens,
            "{} of {} prefilled",
            second.prefilled_tokens,
            second.prompt_tokens
        );
        assert_eq!(session.messages().len(), 4);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A conversation that cannot fit is refused, and leaves no trace.
    #[test]
    fn test_overrun_is_refused() {
        let dir =
            std::env::temp_dir().join(format!("bunsen-tool-chat-overrun-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let chat = toy_chat(&dir);
        let config = ChatSessionConfig::new()
            .with_max_new_tokens(16)
            .with_context(Some(20));
        let mut session = chat.session(config, &cpu_device());
        bunsen::errors::testing::ErrorMatcher::refused()
            .message_contains("overrun")
            .assert_err(&session.send("hello hello hello", &mut |_| {}));
        assert!(session.messages().is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn test_split_thinking() {
        let reply = |text: &str| ChatReply {
            text: text.to_string(),
            ids: Vec::new(),
            stop: StopReason::Length,
            prompt_tokens: 0,
            prefilled_tokens: 0,
            prefill_time: Duration::ZERO,
            decode_time: Duration::ZERO,
        };
        assert_eq!(
            reply("<think>\nhm\n</think>\n\nBlue.").split_thinking(),
            (Some("hm"), "Blue.")
        );
        assert_eq!(reply("Blue.").split_thinking(), (None, "Blue."));
    }
}
