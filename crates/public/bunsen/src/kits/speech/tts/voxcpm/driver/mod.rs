//! # The engine and its driver
//!
//! [`VoxCpmEngine`]: `VoxCPM`'s half of the
//! [TTS driver](crate::kits::speech::tts::driver): a text, its instruction (a
//! tone) and its declared inline tags (Caramel-2's pauses) to a take's
//! patches over a stock voice ([`VoxCpmTake`](super::VoxCpmTake)), its noise
//! drawn from the request's seed, the best of several candidates, rendered
//! whole by the vocoder, or streamed a patch a step through the vocoder's
//! stream ([`CARAMEL_STREAM_CHUNKS`] is the release's chunking).
//!
//! [`CaramelBestOfScorer`] is the release's choice among a take's candidates
//! (its best-of-N, [`best_of`](super::VoxCpmTakeConfig::best_of)): each
//! candidate's harmonic clarity and vocal fry (by FFT autocorrelation), the
//! murmur in its pauses, its latents' match with the voice's reference latent,
//! its length against the others' and its ending, weighed as the release
//! weighs them. A stream speaks a take's first candidate, and says so.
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

mod best_of;
mod engine;
mod master;

pub use best_of::*;
pub use engine::*;
pub use master::*;

#[cfg(all(test, feature = "store"))]
mod best_of_test;
#[cfg(all(test, feature = "store"))]
mod master_test;
#[cfg(all(test, feature = "store"))]
mod toy_tests;
