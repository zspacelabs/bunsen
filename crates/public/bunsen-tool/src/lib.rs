//! # bunsen-tool
//!
//! `bunsen-tool` is bunsen's models on the command line, a command group per
//! kit area: `bunsen-tool images` (one command group per task: `images
//! classify`, `images embed`, `images detect` with instance masks, `images
//! segment`, `images depth`), `bunsen-tool language` (`language chat` with a
//! Qwen3, Qwen3.5, Gemma, Llama, nanochat or `OLMoE` checkpoint, `language
//! generate`, a text continued by a base model, `language decide`, typed
//! questions about a context answered by a Laya decision model) and
//! `bunsen-tool speech` (`speech transcribe`, speech to text, `speech
//! diarize`, who spoke when, `speech speak`, text to speech); beside them,
//! `bunsen-tool text` (text normalization on its own), `bunsen-tool cache`
//! (the weights cache), `bunsen-tool catalog`, `bunsen-tool summary` and
//! `bunsen-tool devices`. Its README is the binary's guide.
//!
//! The library is all of it, one module per command, each with what the
//! command runs and its command tree, nested as the commands are: a
//! `{group}_command_group` per group, a `{group}_{command}` per command, every
//! type named by its command path (`DecideRunCommand`, `ChatRunCommand`)
//! and re-exported at the command's module:
//!
//! - [`images`]: image classification, features, object detection, semantic
//!   segmentation and depth; [`images::ImagesCommandGroup`].
//! - [`language`]: the `language` group ([`language::LanguageCommandGroup`]),
//!   over [`chat`] (the chat driver; [`chat::ChatCommandGroup`]), [`generate`]
//!   (text continuation with a base model; [`generate::GenerateCommandGroup`])
//!   and [`decide`] (Laya decisions on typed questions;
//!   [`decide::DecideCommandGroup`]).
//! - `speech` (feature `speech`): the `speech` group
//!   (`speech::SpeechCommandGroup`), over `asr` (presets and model families for
//!   speech to text, the diarizer, the stream drivers, the publishers;
//!   `asr::AsrCommandGroup`, `asr::AsrDiarizeCommandGroup`) and `tts` (text to
//!   speech with ZONOS3-Mini or Qwen3-TTS; `tts::TtsCommandGroup`).
//! - [`text`]: text normalization on its own; [`text::TextCommandGroup`].
//! - [`summary`] and [`devices`]: the builds this binary runs, in brief, by
//!   command, contract and publisher; the backends and their devices.
//! - [`support`]: what the command trees share.

#[cfg(feature = "speech")]
pub mod asr;
pub mod chat;
pub mod decide;
pub mod devices;
pub mod generate;
pub mod images;
pub mod language;
#[cfg(feature = "speech")]
pub mod speech;
pub mod summary;
pub mod support;
pub mod text;
#[cfg(feature = "speech")]
pub mod tts;
