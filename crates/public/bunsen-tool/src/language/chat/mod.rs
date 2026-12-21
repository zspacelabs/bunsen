//! Chat with a checkpoint of any of bunsen's language model families, each
//! loaded by whichever kit builds it: Qwen3, Llama and `OLMoE`
//! ([`bunsen::kits::language::generation::attention_lm`]), Qwen3.5
//! ([`bunsen::kits::language::generation::hybrid_lm`]), Gemma
//! ([`bunsen::kits::language::generation::gemma`]), Llama 3.2 Vision, text
//! only ([`bunsen::kits::language::generation::mllama`]), or nanochat
//! ([`bunsen::kits::language::generation::nanochat`]): what turns a
//! conversation into the ids the model reads and its ids back into text, and
//! the driver that holds a conversation in the model's decode state.
//!
//! - [`ChatModel`] and [`ChatSession`]: the shared, immutable half of a chat (a
//!   loaded checkpoint and its files) and one conversation (its messages and
//!   the cache that holds them), over an [`LmChat`]: the checkpoint's model,
//!   type-erased
//!   ([`DynCachedLm`](bunsen::kits::language::generation::driver::DynCachedLm)),
//!   whatever its kit, and what turns a conversation into its ids and its ids
//!   into text. [`send`](ChatSession::send) streams a reply through
//!   [`decode_cached_observed`](bunsen::kits::support::decoding::decode_cached_observed),
//!   and prefills only what the cache does not already hold.
//! - [`search_config`]: the search a checkpoint's generation policy says;
//!   [`SamplingArgs`], the flags over it, and `--stats`; [`DecodeArgs`], those
//!   with an output's length and its KV cache, as chat and generate take them.
//! - Every family's tokenizer is a
//!   [`BunsenTokenizer`](bunsen::kits::support::tokens::BunsenTokenizer):
//!   Qwen3's, Qwen3.5's, Gemma's, Llama's (Llama 3.2 Vision's too) and
//!   `OLMoE`'s from their `tokenizer.json`, nanochat's from its
//!   `tokenizer.pkl`; a chat holds it as a
//!   [`Tokenizer`](bunsen::kits::support::tokens::Tokenizer).
//! - [`ChatTemplate`] and [`ChatMessage`]: a checkpoint's chat template, a
//!   conversation rendered as `transformers` renders it.
//! - [`NanoChatLayout`]: a nanochat checkpoint's chat, through its tokenizer,
//!   and upstream's conversation layout, as upstream renders it.
//!
//! - [`LanguageChatTask`]: the checkpoints the commands choose among, every
//!   family's builds in the catalog (or one family's), the defaults, and each
//!   family's `default`; a command chooses by its `--model`s and its selection
//!   and preset flags.
//!
//! `bunsen-tool language chat` runs them. Its `list`, `fetch`, `run` and
//! `repl` take a checkpoint of any family by its name, or with `--family`
//! (`qwen3`, `qwen3_5`, `gemma`, `llama`, `nanochat`, `olmo`, `mllama`) one
//! family's, its own default by default. A Llama 3.2 Vision (`mllama`) chats
//! in text: no command gives it an image.
//!
//! ```text
//! bunsen-tool language chat list
//! bunsen-tool cache list qwen3
//! bunsen-tool language chat run --device wgpu --no-think "What is the capital of France?"
//! bunsen-tool language chat repl --device wgpu --model qwen3-4b-instruct-2507 --stats
//! bunsen-tool language chat list --family nanochat --urls
//! bunsen-tool language chat repl --family nanochat --device cuda
//! bunsen-tool language chat run --family mllama --device cuda "What is the capital of France?"
//! ```

mod backend;
mod chat_command_group;
mod chat_select;
mod chat_think_flags;
mod decode_args;
mod generation;
mod nanochat_chat;
mod nanochat_layout;
mod sampling_args;
mod session;
mod template;

pub use backend::*;
pub use chat_command_group::*;
pub use chat_select::*;
pub use chat_think_flags::*;
pub use decode_args::*;
pub use generation::*;
pub use nanochat_chat::*;
pub use nanochat_layout::*;
pub use sampling_args::*;
pub use session::*;
pub use template::*;
