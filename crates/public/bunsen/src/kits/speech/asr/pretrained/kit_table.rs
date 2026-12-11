//! The speech recognition kits' table.

use alloc::{
    boxed::Box,
    vec,
    vec::Vec,
};

use crate::{
    data::builds::KitFactory,
    errors::BunsenResult,
    kits::speech::asr::{
        parakeet::pretrained::default_parakeet_factory,
        qwen3_asr::pretrained::default_qwen3_asr_factory,
        voxtral::pretrained::default_voxtral_factory,
        whisper::pretrained::default_whisper_factory,
    },
};

/// Every speech recognition kit's factory, in the order a listing shows them. A
/// new kit is one entry here.
///
/// # Errors
/// When a kit's factory doesn't build.
pub fn asr_kit_factories() -> BunsenResult<Vec<Box<dyn KitFactory>>> {
    Ok(vec![
        Box::new(default_whisper_factory()?),
        Box::new(default_parakeet_factory()?),
        Box::new(default_qwen3_asr_factory()?),
        Box::new(default_voxtral_factory()?),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kits::speech::asr::{
        parakeet::pretrained::PARAKEET_KIT,
        qwen3_asr::pretrained::QWEN3_ASR_KIT,
        voxtral::pretrained::VOXTRAL_KIT,
        whisper::pretrained::WHISPER_KIT,
    };

    /// Each kit is listed once, with rows.
    #[test]
    fn test_kits() {
        let kits = asr_kit_factories().unwrap();
        let names: Vec<&str> = kits.iter().map(|k| k.kit()).collect();
        assert_eq!(
            names,
            [WHISPER_KIT, PARAKEET_KIT, QWEN3_ASR_KIT, VOXTRAL_KIT]
        );
        for kit in &kits {
            assert!(!kit.rows().unwrap().is_empty(), "{}", kit.kit());
        }
    }
}
