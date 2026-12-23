//! # The engine and its driver
//!
//! [`VoxCpmEngine`]: `VoxCPM`'s half of the
//! [TTS driver](crate::kits::speech::tts::driver): a text, its instruction (a
//! tone) and its declared inline tags (Caramel-2's pauses) to a take's
//! patches over a stock voice ([`VoxCpmTake`](super::VoxCpmTake)), its noise
//! drawn from the request's seed, rendered whole by the vocoder, or streamed
//! a patch a step through the vocoder's stream
//! ([`CARAMEL_STREAM_CHUNKS`] is the release's chunking).
//! [`VoxCpmDriver`] is the driver over it ([`voxcpm_driver`]); the text is
//! spoken as typed, as the release speaks it.

mod engine;

pub use engine::*;

#[cfg(all(test, feature = "store"))]
mod toy_tests;
