//! # bunsen-tool
//!
//! `bunsen-tool` is bunsen's models on the command line: `bunsen-tool asr`
//! (speech to text, and who spoke when), `bunsen-tool tts` (text to speech),
//! `bunsen-tool chat` (chat with a Qwen3, Qwen3.5, Gemma, Llama, nanochat or
//! `OLMoE` checkpoint), `bunsen-tool generate` (a text continued by a base
//! model: Olmicro, `OLMoE`, a Llama, Qwen or Gemma), `bunsen-tool decide`
//! (typed questions about a context, answered by a Laya decision model),
//! `bunsen-tool images` (one command per task: `images classify`, `images
//! embed`, `images detect` with instance masks, `images segment`, `images
//! depth`),
//! `bunsen-tool text` (text normalization on its own), `bunsen-tool cache`
//! (the weights cache), `bunsen-tool summary` and `bunsen-tool devices`. Its
//! README is the binary's guide.
//!
//! The library is all of it, one module per command, each with what the
//! command runs and its command tree, nested as the commands are: a
//! `{group}_command_group` per group, a `{group}_{command}` per command, every
//! type named by its command path (`DecideRunCommand`, `ChatKitCommandGroup`)
//! and re-exported at the command's module:
//!
//! - `asr` (feature `speech`): presets and model families for speech to text,
//!   the stream drivers, the publishers; `asr::AsrCommandGroup`.
//! - `tts` (feature `speech`): text to speech with ZONOS3-Mini or Qwen3-TTS;
//!   `tts::TtsCommandGroup`.
//! - [`chat`]: the chat driver; [`chat::ChatCommandGroup`].
//! - [`decide`]: Laya decisions on typed questions;
//!   [`decide::DecideCommandGroup`].
//! - [`images`]: image classification, features, object detection, semantic
//!   segmentation and depth; [`images::ImagesCommandGroup`].
//! - [`generate`]: text continuation with a base model;
//!   [`generate::GenerateCommand`].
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
pub mod summary;
pub mod support;
pub mod text;
#[cfg(feature = "speech")]
pub mod tts;
