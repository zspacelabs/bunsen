//! # `VoxCPM`
//!
//! `OpenBMB`'s `VoxCPM` text-to-speech line, tokenizer-free: a language model
//! over text and patches of continuous audio latents, each patch generated
//! by a flow-matching diffusion transformer and fed back through a local
//! encoder; Cloudy's Caramel-2, a distilled `VoxCPM2`, is its first
//! checkpoint.
//!
//! - [`blocks`]: the Modules it is built from, each with its config.
//!   - The language models, [`VoxCpmBackbone`](blocks::VoxCpmBackbone): a base
//!     model over the text and each patch, its output quantized at patches, and
//!     a residual model over the base model's output; their last hidden states
//!     condition the next patch and the stop head. A decode starts over a
//!     voice's stored key/value prefixes.
//!   - The local encoder, [`VoxCpmLocalEncoder`](blocks::VoxCpmLocalEncoder)
//!     (`LocEnc`): each patch of latents to one row for the language model, the
//!     output of a bidirectional stack at a learned token put before the patch.
//!   - The local diffusion transformer,
//!     [`VoxCpmLocalDit`](blocks::VoxCpmLocalDit) (`LocDiT`): a patch's flow
//!     velocity from a bidirectional stack over the language models' state
//!     (`mu`), a time condition, the previous patch and the state; solved from
//!     noise by [`ops::flow`](crate::ops::flow), guided by classifier-free
//!     guidance, through [`VoxCpmLocalDitField`](blocks::VoxCpmLocalDitField).
//!   - The three together, [`VoxCpmModel`](blocks::VoxCpmModel).
//!   - The vocoder, [`VoxCpmVocoderConfig`](blocks::VoxCpmVocoderConfig): the
//!     patches' latents to a waveform.
//! - The prompt, [`VoxCpmPromptConfig`]: the BOS, an instruction (a tone) in
//!   parentheses, the text split at its declared inline tags (Caramel-2's
//!   pauses, [`CARAMEL_PAUSE_TAGS`]), the audio start.
//! - A take, [`VoxCpmTake`] under a [`VoxCpmTakeConfig`]: patches generated one
//!   at a time for one or more rows of noise, each row ended by the stop head
//!   past a minimum, the take by its rows or its cap.
//! - A stored voice, [`VoxCpmVoice`]: the language models' key/value prefixes
//!   over a reference recording, and its reference latent.
//! - [`VoxCpmConstruct`]: a loaded model, its acoustic model and vocoder with
//!   their configs, the prompt layout, the release's take settings, the voices
//!   and the tokenizer's file.
//! - [`pretrained`] (features `store` and `cache`): the named checkpoint,
//!   `cloudy/caramel/caramel-2`, and the factory that loads it into a
//!   construct, one loader per upstream layout (`caramel`).
//! - [`interop`]: its checkpoints' ecosystems. [`interop::caramel`] reads
//!   Caramel-2's release: its `config.json`, its model's and vocoder's names
//!   and layouts, its voices.
//! - `testing` (feature `testing`): the toy Caramel-2 the kit's tests run
//!   against caramel.py, `VoxCpmToy`.
//!
//! ## Discussion
//!
//! `VoxCPM` is `OpenBMB`'s (`OpenBMB/VoxCPM`, Apache-2.0), its stacks
//! `MiniCPM` 4's layer. Caramel-2 is Cloudy's (`naklecha/caramel-2`,
//! Apache-2.0), run by its own MLX reference, caramel.py.

pub mod blocks;
pub mod interop;

mod construct;
mod prompt;
mod take;
mod voices;

pub use construct::*;
pub use prompt::*;
pub use take::*;
pub use voices::*;

#[cfg(all(feature = "store", feature = "cache"))]
pub mod pretrained;

#[cfg(all(feature = "testing", feature = "store"))]
pub mod testing;

#[cfg(all(test, feature = "store"))]
mod backbone_toy_tests;
#[cfg(all(test, feature = "store"))]
mod interop_toy_tests;
#[cfg(all(test, feature = "store"))]
mod local_toy_tests;
#[cfg(all(test, feature = "store"))]
mod model_toy_tests;
