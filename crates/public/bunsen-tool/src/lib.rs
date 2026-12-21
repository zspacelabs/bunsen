//! # bunsen-tool
//!
//! `bunsen-tool` is bunsen's models on the command line, a command group per
//! kit area: `bunsen-tool images` (one command group per task: `images
//! classify`, `images embed`, `images detect` with instance masks, `images
//! segment`, `images depth`), `bunsen-tool video` (`video depth`, a depth
//! map per frame of a video, or of a camera's as it captures), `bunsen-tool
//! language` (`language chat` with a Qwen3, Qwen3.5, Gemma, Llama, Llama 3.2
//! Vision (text only), nanochat or `OLMoE` checkpoint, `language generate`, a
//! text continued by a base model, `language decide`, typed questions about a
//! context answered by a Laya decision model) and `bunsen-tool speech` (`speech
//! transcribe`, speech to text, `speech diarize`, who spoke when, `speech
//! speak`, text to speech); beside them, `bunsen-tool text` (text normalization
//! on its own), `bunsen-tool cache` (the weights cache), `bunsen-tool catalog`,
//! `bunsen-tool summary` and `bunsen-tool devices`. Its README is the binary's
//! guide.
//!
//! The library is all of it, its module tree the command tree: a module per
//! kit area and, within it, one per task, each with what the task runs and
//! its command tree, nested as the commands are: a `{group}_command_group`
//! per group, a `{group}_{command}` per command, every command type named by
//! its command path (`LanguageDecideRunCommand`, `SpeechTranscribeRunCommand`)
//! and re-exported at its task's module:
//!
//! - [`images`]: image classification, features, object detection, semantic
//!   segmentation and depth; [`images::ImagesCommandGroup`].
//! - [`language`]: the `language` group ([`language::LanguageCommandGroup`]),
//!   over [`language::chat`] (the chat driver), [`language::generate`] (text
//!   continuation with a base model) and [`language::decide`] (Laya decisions
//!   on typed questions), and the model families chat and generate share
//!   ([`language::LmFamily`]).
//! - `speech` (feature `speech`): the `speech` group
//!   (`speech::SpeechCommandGroup`), over `speech::transcribe` (presets and
//!   model families for speech to text, the stream drivers, the publishers),
//!   `speech::diarize` (who spoke when, with Sortformer) and `speech::speak`
//!   (text to speech with ZONOS3-Mini or Qwen3-TTS).
//! - [`video`]: the image tasks over a video's frames, depth, and a camera's
//!   live (features `ffmpeg` and `preview`); [`video::VideoCommandGroup`].
//! - [`text`]: text normalization on its own; [`text::TextCommandGroup`].
//! - [`summary`] and [`devices`]: the builds this binary runs, in brief, by
//!   command, contract and publisher; the backends and their devices.
//! - [`support`]: what the command trees share.

pub mod devices;
pub mod images;
pub mod language;
#[cfg(feature = "speech")]
pub mod speech;
pub mod summary;
pub mod support;
pub mod text;
pub mod video;
