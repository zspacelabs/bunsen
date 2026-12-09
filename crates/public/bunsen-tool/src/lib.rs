//! # bunsen-tool
//!
//! `bunsen-tool` is bunsen's models on the command line: `bunsen-tool asr`
//! (speech to text, and who spoke when), `bunsen-tool chat` (chat with a
//! Qwen3, Qwen3.5, Gemma or nanochat checkpoint), `bunsen-tool generate`
//! (a text continued by a base model: Olmicro, a Llama), `bunsen-tool decide`
//! (typed questions about a context, answered by a Laya decision model),
//! `bunsen-tool classify` and `bunsen-tool embed` (image classification and
//! image features with a timm or torchvision checkpoint), `bunsen-tool detect`
//! (the objects in images, with a YOLO detector),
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
//! - [`classify`]: image classification; [`classify::ClassifyCommandGroup`].
//! - [`embed`]: image features; [`embed::EmbedCommandGroup`].
//! - [`detect`]: object detection; [`detect::DetectCommandGroup`].
//! - [`generate`]: text continuation with a base model;
//!   [`generate::GenerateCommand`].
//! - [`text`]: text normalization on its own; [`text::TextCommandGroup`].
//! - [`summary`] and [`devices`]: the builds this binary runs, in brief, by
//!   command, contract and publisher; the backends and their devices.
//! - [`support`]: what the command trees share.

#[cfg(feature = "speech")]
pub mod asr;
pub mod chat;
pub mod classify;
pub mod decide;
pub mod detect;
pub mod devices;
pub mod embed;
pub mod generate;
pub mod summary;
pub mod support;
pub mod text;
#[cfg(feature = "speech")]
pub mod tts;
