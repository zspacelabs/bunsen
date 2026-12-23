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
//!
//! [`caramel_release_master`] is the release's mastering as a driver audio
//! stage: a 72 Hz high-pass, +1 dB of presence at 2.7 kHz, an Opus round
//! trip (by an `ffmpeg` binary, with the `ffmpeg` feature; skipped with a note
//! without it), and -16 LUFS under a peak limiter, each take in turn. A driver
//! masters with it when its config says so
//! ([`TtsDriverConfig::master`](crate::kits::speech::tts::driver::TtsDriverConfig::master));
//! [`voxcpm_driver`]'s takes are the raw render.

mod engine;
mod master;

pub use engine::*;
pub use master::*;

#[cfg(all(test, feature = "store"))]
mod master_test;
#[cfg(all(test, feature = "store"))]
mod toy_tests;
