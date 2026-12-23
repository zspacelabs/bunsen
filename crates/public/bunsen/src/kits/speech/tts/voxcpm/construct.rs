//! A loaded `VoxCPM` model.

use alloc::{
    collections::BTreeMap,
    string::String,
};
use std::path::PathBuf;

use super::{
    VoxCpmPromptConfig,
    VoxCpmTakeConfig,
    VoxCpmVoice,
    blocks::{
        VoxCpmModel,
        VoxCpmModelConfig,
        VoxCpmVocoderConfig,
    },
};
use crate::blocks::signals::DacDecoder;

/// What a `VoxCPM` pretrained loads to: the acoustic model and the vocoder
/// with their configs, the prompt layout, the release's take settings, the
/// output's sample rate, the stock voices, and the tokenizer's file, unread.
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

    /// The `tokenizer.json`.
    pub tokenizer: PathBuf,
}
