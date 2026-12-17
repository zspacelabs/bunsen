//! # The LM crates' greedy decode and header checks
//!
//! What the language-model validation crates share of their greedy decode
//! checks (feature `lm`): each crate decodes its reference's prompt and
//! tokens through bunsen's cache, and holds the logits to the reference's
//! record. And their header checks: a checkpoint too large to load, held to
//! its kit's model from its shards' headers.
//!
//! - [`GreedyRecord`]: one greedy decode of the reference, as a fixture records
//!   it; [`EncodeCase`], one text the reference's tokenizer encodes.
//! - [`NEAR_TIE`] and [`BF16_NEAR_TIE`]: the margins under which a greedy step
//!   may go either way; [`bf16_logits_tolerance`], a bf16 prefill's logits
//!   against the reference's bf16 ones; [`long_bf16_logits_bound`], the same at
//!   the end of a long conversation.
//! - [`assert_decode`]: a decode held to its record; [`assert_bf16_row`], a
//!   row's bf16 decodes through every KV cache storage held to theirs;
//!   [`assert_greedy_steps`], a decode's tokens held to a reference's but at
//!   its near-ties, which [`report_near_ties`] puts in bunsen's tolerance
//!   report.
//! - [`decode_through_state`]: a decode through the model's decode state
//!   ([`CachedLm`](bunsen::kits::language::generation::driver::CachedLm));
//!   [`decode_through_kv_cache`], one through a flat KV cache that grows a
//!   chunk at a time.
//! - [`assert_row_header`]: a row's checkpoint held to its kit's model from its
//!   shards' headers alone.

mod checks;
mod decode;
mod header;
mod record;

pub use checks::*;
pub use decode::*;
pub use header::*;
pub use record::*;
