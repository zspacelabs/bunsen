//! Chat with bunsen's Qwen3 ([`bunsen::kits::language::generation::qwen3`]),
//! Gemma ([`bunsen::kits::language::generation::gemma`]), Llama
//! ([`bunsen::kits::language::generation::llama`]) or nanochat
//! ([`bunsen::kits::language::generation::nanochat`]): what turns a
//! conversation into the ids the model reads and its ids back into text, and
//! the driver that holds a conversation on the KV cache.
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
//!   [`SamplingArgs`], the flags over it, and `--stats`.
//! - Every family's tokenizer is a
//!   [`BunsenTokenizer`](bunsen::kits::support::tokens::BunsenTokenizer):
//!   Qwen3's, Qwen3.5's, Gemma's, Llama's and `OLMoE`'s from their
//!   `tokenizer.json`, nanochat's from its `tokenizer.pkl`; a chat holds it as
//!   a [`Tokenizer`](bunsen::kits::support::tokens::Tokenizer).
//! - [`ChatTemplate`] and [`ChatMessage`]: a checkpoint's chat template, a
//!   conversation rendered as `transformers` renders it.
//! - [`NanoChatLayout`]: a nanochat checkpoint's chat, through its tokenizer,
//!   and upstream's conversation layout, as upstream renders it.
//!
//! - [`choose_checkpoint`]: the checkpoint a command chooses, by its `--model`s
//!   and its selection and preset flags, among every family's builds in the
//!   built-in catalog (or one family's) ([`chat_menu`]: the builds, the
//!   defaults, and each family's `default`).
//!
//! `bunsen-tool language chat` runs them. Its `list`, `fetch`, `run` and
//! `repl` take a checkpoint of any family by its name, or with `--family`
//! (`qwen3`, `qwen3.5`, `gemma`, `llama`, `nanochat`, `olmo`) one family's,
//! its own default by default:
//!
//! ```text
//! bunsen-tool language chat list
//! bunsen-tool cache list qwen3
//! bunsen-tool language chat run --device wgpu --no-think "What is the capital of France?"
//! bunsen-tool language chat repl --device wgpu --model qwen3-4b-instruct-2507 --stats
//! bunsen-tool language chat list --family nanochat --urls
//! bunsen-tool language chat repl --family nanochat --device cuda
//! ```

mod backend;
mod chat_command_group;
mod chat_select;
mod chat_think_flags;
mod generation;
mod lm_family;
mod nanochat_chat;
mod nanochat_layout;
mod sampling_args;
mod session;
mod template;

pub use backend::*;
pub use chat_command_group::*;
pub use chat_select::*;
pub use chat_think_flags::*;
pub use generation::*;
pub use lm_family::*;
pub use nanochat_chat::*;
pub use nanochat_layout::*;
pub use sampling_args::*;
pub use session::*;
pub use template::*;
