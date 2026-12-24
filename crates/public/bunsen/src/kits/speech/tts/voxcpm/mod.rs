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
//!   past a minimum, the take by its rows, its cap, or the runaway cap over its
//!   rows ([`VoxCpmRunawayCap`]).
//! - A stored voice, [`VoxCpmVoice`]: the language models' key/value prefixes
//!   over a reference recording, and its reference latent.
//! - [`VoxCpmTimedState`]: the construct as a
//!   [`TimedDecode`](crate::kits::support::timing::TimedDecode), for a
//!   throughput harness: the prompt prefilled over a stock voice, then a patch
//!   per step (the flow solve, the stop rule, the local encoder and the
//!   language models' step).
//! - [`VoxCpmConstruct`]: a loaded model, its acoustic model and vocoder with
//!   their configs, the prompt layout, the release's take settings, the voices,
//!   the languages and the tokenizer's file; its release's engine config
//!   ([`engine_config`](VoxCpmConstruct::engine_config)).
//! - [`driver`]: the model as a TTS engine,
//!   [`VoxCpmEngine`](driver::VoxCpmEngine): its stock voices
//!   ([`CARAMEL_VOICES`]), a tone as its instruction, its pause tags as its
//!   inline markup, a take's noise drawn from its seed, a take the best of its
//!   candidates by the release's scorer
//!   ([`CaramelBestOfScorer`](driver::CaramelBestOfScorer)), a take streamed a
//!   patch a step through the vocoder's stream;
//!   [`VoxCpmDriver`](driver::VoxCpmDriver) is the [TTS driver](super::driver)
//!   over it.
//! - [`pretrained`] (features `store` and `cache`): the named checkpoints,
//!   `cloudy/caramel/caramel-2` and its community fine-tunes
//!   (`pratos/caramel/caramel-2-hindi-marathi`,
//!   `ekremcet/caramel/caramel-2-tr`), and the factory that loads one into a
//!   construct, one loader per upstream layout (`caramel`).
//! - [`interop`]: its checkpoints' ecosystems. [`interop::caramel`] reads
//!   Caramel-2's release: its `config.json`, its model's and vocoder's names
//!   and layouts, its voices.
//! - `testing` (feature `testing`): the toy Caramel-2 the kit's tests run
//!   against caramel.py, `VoxCpmToy`.
//!
//! ## Discussion
//!
//! `VoxCPM` is `OpenBMB`'s ([Zhou et al. 2025][ref:zhou2025voxcpm];
//! `OpenBMB/VoxCPM`, Apache-2.0), its stacks `MiniCPM` 4's layer, their
//! rotary embedding [`LongRoPE`][ref:ding2024longrope]; `VoxCPM2`
//! ([Zhou et al. 2026][ref:zhou2026voxcpm2]) is the same design at 2B
//! parameters, in 30 languages at 48 kHz.
//!
//! Caramel-2 ([Cloudy 2026][ref:cloudy2026caramel]; `naklecha/caramel-2`)
//! is Copyright 2026 Cloudy Softwares Inc. (<https://cloudy.so>), licensed
//! under Apache-2.0, and distilled from `VoxCPM2` by `OpenBMB` (Apache-2.0),
//! as its NOTICE states; it is run by its own MLX reference, caramel.py.
//! bunsen ships neither's weights nor code: the catalog row fetches the
//! release from its hub repository.
//!
//! The architecture, and how Caramel-2 fills it, is
//! [the modelopedia's `VoxCPM` page][mp:voxcpm].
//!
//! [mp:voxcpm]: https://zspacelabs.ai/bunsen/book/modelopedia/f-voxcpm.html
//! [ref:cloudy2026caramel]: https://huggingface.co/naklecha/caramel-2
//! [ref:ding2024longrope]: https://arxiv.org/abs/2402.13753
//! [ref:zhou2025voxcpm]: https://arxiv.org/abs/2509.24650
//! [ref:zhou2026voxcpm2]: https://arxiv.org/abs/2606.06928

pub mod blocks;
pub mod driver;
pub mod interop;

mod construct;
mod prompt;
mod take;
mod timed_decode;
mod voices;

pub use construct::*;
pub use prompt::*;
pub use take::*;
pub use timed_decode::*;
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
