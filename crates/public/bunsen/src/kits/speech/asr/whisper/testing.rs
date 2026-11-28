//! Testing support for Whisper: [`tiny_whisper`], the tiny model the kit's
//! decoder and driver tests run.

use burn::tensor::Device;

use crate::{
    burner::module::ModuleInit,
    kits::speech::asr::whisper::blocks::{
        Whisper,
        WhisperApiConfig,
    },
};

/// A tiny Whisper on `device`: 8 mel bins, width 64 (whole attention heads),
/// a 16-frame audio window, one encoder and one decoder layer, a vocabulary
/// of `vocab` and a text context of `max_text_ctx`. With a `seed`, the
/// device's RNG is seeded first, so the weights are the same on every run;
/// the caller is then `#[serial]`.
pub fn tiny_whisper(
    vocab: usize,
    max_text_ctx: usize,
    seed: Option<u64>,
    device: &Device,
) -> Whisper {
    if let Some(seed) = seed {
        device.seed(seed);
    }
    WhisperApiConfig::new(8, vocab, 64, 16, 1, max_text_ctx, 1).init(device)
}
