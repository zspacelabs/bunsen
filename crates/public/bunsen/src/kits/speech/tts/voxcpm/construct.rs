//! A loaded `VoxCPM` model.

use alloc::{
    collections::BTreeMap,
    string::String,
    vec::Vec,
};
use std::path::PathBuf;

use super::{
    CARAMEL_VOICES,
    VoxCpmPromptConfig,
    VoxCpmTakeConfig,
    VoxCpmVoice,
    blocks::{
        VoxCpmModel,
        VoxCpmModelConfig,
        VoxCpmVocoderConfig,
    },
    driver::VoxCpmEngineConfig,
};
use crate::blocks::signals::DacDecoder;

/// What a `VoxCPM` pretrained loads to: the acoustic model and the vocoder
/// with their configs, the prompt layout, the release's take settings, the
/// output's sample rate, the stock voices, the languages, and the
/// tokenizer's file, unread.
#[derive(Debug)]
pub struct VoxCpmConstruct {
    /// The acoustic model: the language models, the local encoder and the
    /// local diffusion transformer.
    pub model: VoxCpmModel,

    /// Its config.
    pub model_config: VoxCpmModelConfig,

    /// The vocoder: patches' latents to a waveform.
    pub vocoder: DacDecoder,

    /// Its config.
    pub vocoder_config: VoxCpmVocoderConfig,

    /// The prompt layout: the BOS, the audio start, and the declared inline
    /// tags.
    pub prompt: VoxCpmPromptConfig,

    /// The release's take: each patch's flow solve, the stop rule and the
    /// cap.
    pub take: VoxCpmTakeConfig,

    /// The output's sample rate, in Hz.
    pub sample_rate: u32,

    /// The stock voices, by name.
    pub voices: BTreeMap<String, VoxCpmVoice>,

    /// The languages the release speaks, each a language tag (`en`); the
    /// first is its default.
    pub languages: Vec<String>,

    /// The `tokenizer.json`.
    pub tokenizer: PathBuf,
}

impl VoxCpmConstruct {
    /// The release's default voice: the first of [`CARAMEL_VOICES`] the
    /// construct has, else its first by name; `None` without voices.
    pub fn default_voice(&self) -> Option<&str> {
        CARAMEL_VOICES
            .iter()
            .map(|(name, _)| *name)
            .find(|name| self.voices.contains_key(*name))
            .or_else(|| self.voices.keys().next().map(String::as_str))
    }

    /// The release's engine config: [`VoxCpmEngineConfig`]'s defaults
    /// (Caramel-2's release) with the construct's [`default_voice`](Self::default_voice)
    /// and [`languages`](Self::languages), each where it has one.
    pub fn engine_config(&self) -> VoxCpmEngineConfig {
        let mut config = VoxCpmEngineConfig::new();
        if let Some(voice) = self.default_voice() {
            config.default_voice = voice.into();
        }
        if !self.languages.is_empty() {
            config.languages = self.languages.clone();
        }
        config
    }
}
