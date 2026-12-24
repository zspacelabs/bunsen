//! # The TTS driver
//!
//! One driver for every text-to-speech model: [`TtsDriver`] owns what does
//! not depend on the model, and a model plugs in as a [`TtsEngine`].
//!
//! - [`TtsRequest`]: a text, its voice ([`TtsVoiceChoice`]), language,
//!   instruction, seed, length and sampling ([`TtsSamplingOverrides`]).
//! - Request stages ([`TtsRequestStage`]), run in order before the engine: the
//!   text through a normalizer ([`TtsTextStage`]), an instruction dropped on
//!   request ([`StripInstruction`]), or a caller's own. A stage that drops
//!   input says so ([`TtsStageNote`]).
//! - Inline tags: an engine declares the tags it reads in a text
//!   ([`TtsCapabilities::markup`], an
//!   [`InlineMarkup`](crate::kits::support::text::InlineMarkup)); the text
//!   stage passes them through as written, and no take splits one.
//! - Long text: split into takes at sentence, clause and word boundaries
//!   ([`tts_split_text`]), each take seeded in turn, the takes joined by a
//!   short gap ([`TtsDriverConfig`]).
//! - Mastering: an audio stage ([`TtsAudioStage`], the config's
//!   [`master`](TtsDriverConfig::master)) each take's samples go through after
//!   the engine renders them, before the takes are joined: a named list of
//!   steps ([`TtsAudioStep`]: Butterworth filters, a peaking EQ, a round trip
//!   through the Opus codec ([`OpusRoundTrip`], by an `ffmpeg` binary with the
//!   `ffmpeg` feature; skipped with a note without it), loudness normalization
//!   under a peak limiter). A stream is not mastered, and says so in a note.
//! - [`TtsEngine`]: a model's capabilities ([`TtsCapabilities`]), voices
//!   ([`TtsVoiceInfo`]), its voice and language resolution, its take and its
//!   render ([`TtsTakeInfo`]).
//! - Cloned voices, in two levels: a [`TtsVoiceReference`], model-free (its
//!   reference clips at their own rates, its transcript, what was given of the
//!   speaker; saved as a directory, `reference.json` a
//!   [`TtsVoiceReferenceRecord`]; with `audio` and `cache`,
//!   `TtsVoiceReference::collect` makes one from clips, the ingest and annotate
//!   stages, and `read_dir` reads one), from which an engine builds a
//!   [`TtsVoicePrint`] of its own ([`TtsEngine::build_voice`], in one of its
//!   [`TtsCloneMode`]s): tensors, and the [`TtsVoiceIdentity`] of the build
//!   that made it (with `store`, a safetensors file, the identity its only
//!   metadata). A request speaks in one as [`TtsVoiceChoice::Print`].
//! - [`TtsSynthesizer`]: the driver as a trait object, what a tool or a test
//!   holds whatever the model; its output is [`TtsSpeech`].
//! - Streams: a request's speech as events pulled one at a time
//!   ([`TtsDriver::stream`], [`TtsSynthesizer::stream`]: [`TtsSpeechStream`],
//!   [`TtsEvent`]), each take generated a step at a time by its engine
//!   ([`TtsEngine::start_stream`], [`TtsTakeStream`]) and its final frames
//!   decoded in groups ([`TtsChunkPolicy`]). Joined, the stream's audio is the
//!   whole synthesis' without the master.
//!
//! The engines: ZONOS3's
//! ([`Zonos3Engine`](crate::kits::speech::tts::zonos3::driver::Zonos3Engine)),
//! Qwen3-TTS's
//! ([`Qwen3TtsEngine`](crate::kits::speech::tts::qwen3_tts::driver::Qwen3TtsEngine))
//! and `VoxCPM`'s
//! ([`VoxCpmEngine`](crate::kits::speech::tts::voxcpm::driver::VoxCpmEngine)).
//!
//! A request's instruction is refused by an engine that takes none unless the
//! driver is told to strip it
//! ([`strip_instruction`](TtsDriverConfig::strip_instruction)): input is
//! dropped only when asked, and then the speech's notes say so.

mod audio_stage;
mod engine;
pub mod interop;
mod opus_round_trip;
mod request;
mod split;
mod stages;
mod stream;
mod tts_driver;
mod voice_print;
mod voice_reference;
#[cfg(all(feature = "audio", feature = "cache"))]
mod voice_reference_dir;

pub use audio_stage::*;
pub use engine::*;
pub use opus_round_trip::*;
pub use request::*;
pub use split::*;
pub use stages::*;
pub use stream::*;
pub use tts_driver::*;
pub use voice_print::*;
pub use voice_reference::*;
#[cfg(all(feature = "audio", feature = "cache"))]
pub use voice_reference_dir::*;

#[cfg(feature = "testing")]
pub mod testing;

#[cfg(test)]
mod tests;
