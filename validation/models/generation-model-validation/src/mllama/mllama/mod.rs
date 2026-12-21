//! # Llama 3.2 Vision cross-check against `transformers`.
//!
//! Validates [`bunsen`]'s Llama 3.2 Vision
//! (`kits::language::generation::mllama`), `llama-3.2-11b-vision-instruct`,
//! against `transformers`' own greedy decodes from an image and a question: in
//! bf16 on cuda (`vision_bf16::`, in the `cuda_bf16` test binary), and in
//! float32 on the CPU by a check run by name (`vision::`, 43 GB). Both feed the
//! model `transformers`' own pixels (its resized image, which bunsen's
//! processor turns into them exactly) and hold bunsen's processing of the
//! original image to `transformers`' within the resampling's rounding, since 40
//! vision layers carry a pixel's rounding into the logits. The decodes run
//! bunsen through the driver's path: the model as the LM kit table serves it
//! ([`DynCachedLm`](bunsen::kits::language::generation::driver::DynCachedLm)),
//! its decode state given the image, prefilled, then stepped
//! ([`vision_decode`]).
//!
//! It also holds `bunsen_tool::language::chat`'s chat template, text only, to
//! `transformers`' (`chat::`: conversations, a system turn among them, its
//! content a string while the other turns' are parts), and a text-only chat
//! session to `transformers`' greedy replies in bf16 on cuda
//! (`chat_session_bf16::`, in the `cuda_bf16` test binary), turn by turn.
//!
//! ## This family hosts nothing
//!
//! The checkpoint comes through bunsen's own pinned row, from Meta's gated
//! `meta-llama/` repo, fetched at run time into the weights cache by the tests
//! that read it (feature **`checkpoints`**). The fixtures are ids, texts,
//! pixels and logits (`validation/tools/gen_mllama_fixtures.py` writes them):
//!
//! - `testdata/mllama/mllama/transformers_vision.json`: the float32 and bf16
//!   greedy decodes of [`VISION_ROWS`] from an image and a question, and the
//!   processor's pixels; with the resized image beside it,
//!   `testdata/mllama/mllama/banana.ROW.png`.
//! - `testdata/mllama/mllama/chat.json`: the chat template of [`CHAT_ROWS`] on
//!   fixed text conversations, rendered at
//!   [`now`](crate::lm_decoder::llama::now).
//! - `testdata/mllama/mllama/chat_replies.json`: the bf16 greedy replies of
//!   [`CHAT_ROWS`] in a two-turn text session.
//!
//! The fixtures' integrity is checked with Llama's
//! ([`lm_decoder::llama`](crate::lm_decoder::llama)'s `test_fixture_integrity`).
//!
//! ## The checks
//!
//! `vision::` is the float32 check, ignored and run by name. `chat::` reads
//! the row's tokenizer files alone, and is a check of the row's in float32
//! (`--dtypes f32`); `vision_bf16::` and `chat_session_bf16::` are its bf16
//! checks (`--dtypes bf16`).

/// The family's rows, fixtures and loaders, shared by its checks.
#[macro_use]
mod support;

pub use support::*;

/// `bunsen_tool::language::chat`'s chat template against `transformers`'.
/// Fetches the row's tokenizer files alone.
#[cfg(all(test, feature = "checkpoints"))]
mod chat;

/// Llama 3.2 Vision in float32, on the CPU, run by name.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod vision;
