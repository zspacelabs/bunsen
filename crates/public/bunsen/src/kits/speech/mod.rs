//! # Speech models
//!
//! Nine kits that work on audio, grouped by the task each does. Each task
//! module holds its kits and the parts of the task that do not depend on the
//! model:
//!
//! - [`asr`]: speech to text. [`asr::driver`] is the model-generic part of a
//!   stream driver; the kits:
//!   - [`whisper`](asr::whisper): `OpenAI`'s Whisper. The model, an index of
//!     pretrained checkpoints, the decoders, and a stream driver that turns
//!     audio written in chunks into timed transcript events.
//!   - [`parakeet`](asr::parakeet): NVIDIA's Parakeet TDT: a `FastConformer`
//!     encoder and a token-and-duration transducer.
//!   - [`qwen3_asr`](asr::qwen3_asr): Qwen's Qwen3-ASR: a Whisper-style audio
//!     encoder feeding a Qwen3 language model.
//!   - [`voxtral`](asr::voxtral): Mistral's Voxtral Realtime, streaming: a
//!     causal audio encoder feeding a Mistral text model, one decoder step per
//!     80 ms of audio.
//! - [`diarization`]: who spoke when. The diarizer seam, turns and RTTM; the
//!   kit:
//!   - [`sortformer`](diarization::sortformer): NVIDIA's Sortformer: per-frame
//!     activity of each speaker, in the order they first speak, streamed
//!     through a speaker cache. `Nemotron-3-Diarization` and the streaming
//!     Sortformer v2 and v2.1.
//! - [`vad`]: voice activity; the kit:
//!   - [`silero_vad`](vad::silero_vad): the Silero voice-activity detector. A
//!     small recurrent model that gives, per chunk of audio, the probability
//!     that it holds speech.
//! - [`tts`]: text to speech. [`tts::driver`] is the model-generic TTS driver;
//!   the kits:
//!   - [`qwen3_tts`](tts::qwen3_tts): Qwen's Qwen3-TTS: a talker over the first
//!     of sixteen audio codebooks, a code predictor for the rest, and the codec
//!     that decodes them.
//!   - [`voxcpm`](tts::voxcpm): `OpenBMB`'s `VoxCPM` line (Cloudy's Caramel-2):
//!     a language model over patches of continuous audio latents, each patch
//!     solved from noise by a flow-matching diffusion transformer, and the
//!     vocoder that decodes them.
//!   - [`zonos3`](tts::zonos3): Zyphra's ZONOS3-Mini: a language model over
//!     rows of audio codec codes and text, without a residual stream, and the
//!     codec that decodes its codes.
//!
//! Beside the tasks, [`support`] holds what more than one task, or more than
//! one kit of a task, shares: the streaming features seam
//! ([`StreamingFeatures`](support::StreamingFeatures)) and the level
//! statistics a front end scales against; [`support::log_mel`], the log-mel
//! front end of Whisper, Qwen3-ASR and Voxtral; and [`support::nemo`], the
//! parts NVIDIA's `NeMo` models share across tasks (the mel front end, `.nemo`
//! checkpoints): Parakeet's and Sortformer's.
//!
//! # How they connect
//!
//! Silero is the voice-activity gate of the Whisper stream driver. The
//! real-time emission presets
//! ([`conservative`](asr::driver::EmissionPolicy::conservative) and
//! [`drafting`](asr::driver::EmissionPolicy::drafting)) decode at
//! the end of each speech region, so their driver needs a
//! [`SileroVad`](vad::silero_vad::SileroVad), attached with
//! [`try_with_vad`](asr::whisper::driver::WhisperStreamDriver::try_with_vad) together
//! with a
//! [`VoiceActivityFilterConfig`](vad::VoiceActivityFilterConfig)
//! that turns the model's probabilities into
//! [`SpeechRegion`](vad::SpeechRegion)s. Each stream then runs
//! Silero in its own context, decodes each closed region as a unit of its
//! own, and skips windows of silence. The offline preset needs no gate.
//!
//! A diarizer attaches to any of the stream drivers the same way, with
//! [`try_with_speakers`](asr::driver::AsrStreamDriver::try_with_speakers): any
//! [`SpeakerActivityModel`](diarization::SpeakerActivityModel), and an
//! [`SpeakerAttribution`](asr::driver::SpeakerAttribution) rule that gives
//! every emitted segment a speaker.
//!
//! Both kits load the same way, through the data layer's
//! [`builds`](crate::data::builds) machinery: a
//! [`ResourceCache`](crate::data::resources::ResourceCache) and a
//! kit factory,
//! [`default_whisper_factory`](asr::whisper::pretrained::default_whisper_factory)
//! (named and bundled checkpoints) or
//! [`default_silero_factory`](vad::silero_vad::pretrained::default_silero_factory)
//! (upstream's 16 kHz safetensors, `silero/vad-16k`). Whisper's text
//! comes through the shared
//! [`Detokenizer`](crate::kits::support::tokens::Detokenizer)
//! seam in [`kits::support::tokens`](crate::kits::support::tokens); its ids
//! need no tokenizer.
//!
//! # Stream state is injected
//!
//! No kit's model owns the state of a stream. Each model is immutable
//! once loaded, and a stream's state lives in a context the caller holds
//! and passes back in, so one loaded model serves several streams, or
//! several caches, in one process:
//!
//! | Shared, immutable | Per stream or per decode |
//! |---|---|
//! | [`SileroVad`](vad::silero_vad::SileroVad) | [`SileroVadContext`](vad::silero_vad::SileroVadContext): the last chunk's tail and the recurrent state |
//! | [`WhisperTextDecoder`](asr::whisper::blocks::WhisperTextDecoder) | [`KVCache`](crate::ops::transformers::attention::KVCache): one decode's keys and values, self- and cross-attention |
//! | [`PerceptiveAudioConverter`](crate::ops::signal::perceptive_audio::PerceptiveAudioConverter) | [`PerceptiveAudioConverterStreamContext`](crate::ops::signal::perceptive_audio::PerceptiveAudioConverterStreamContext): the mel front end's carry |
//! | [`WhisperStreamDriver`](asr::whisper::driver::WhisperStreamDriver) | [`WhisperStreamContext`](asr::whisper::driver::WhisperStreamContext): everything above, for one transcription |
//! | [`Qwen3TtsCodecDecoder`](tts::qwen3_tts::blocks::Qwen3TtsCodecDecoder) | [`Qwen3TtsCodecStreamContext`](tts::qwen3_tts::blocks::Qwen3TtsCodecStreamContext) or [`Qwen3TtsChunkedStreamContext`](tts::qwen3_tts::blocks::Qwen3TtsChunkedStreamContext): every causal layer's state, for one take |
//! | [`Zonos3Codec`](tts::zonos3::blocks::Zonos3Codec) | [`Zonos3CodecStreamContext`](tts::zonos3::blocks::Zonos3CodecStreamContext): the causal layers' state and the tail's held samples, for one take |
//! | [`TtsDriver`](tts::driver::TtsDriver) | [`TtsDriverStream`](tts::driver::TtsDriverStream): one request's takes, each its engine's [`TtsTakeStream`](tts::driver::TtsTakeStream) |
//!
//! The Whisper driver's docs ([`whisper::driver`](asr::whisper::driver)) cover
//! the design: the `write_read` fold, the emission policy, the stream clock,
//! the clamp policy, and voice-activity regions as sub-streams.
//!
//! # A speech kit's layout
//!
//! Every speech kit puts the same piece in the same place:
//!
//! ```text
//! {kit}/
//!   blocks/        every Module and its config, the kit's front end included
//!   driver/        engine.rs: the engine, its config and its seam impl
//!                  (AsrEngine, TtsEngine), the stream aliases, and what only
//!                  the driver uses
//!   construct.rs   {Kit}Construct and {Kit}Policy, re-exported at the kit root
//!   decode.rs      the kit's own decode loop, when it has one
//!   interop/       its checkpoints' ecosystems, on the ladder of names
//!   pretrained/    the factory, its providers and the construct hook
//! ```
//!
//! What more than one kit of a task shares sits beside the task (the ASR
//! [`driver`](asr::driver), [`vad`]'s gate); what more than one task shares,
//! in [`support`].

pub mod asr;
pub mod diarization;
pub mod support;
pub mod tts;
pub mod vad;
