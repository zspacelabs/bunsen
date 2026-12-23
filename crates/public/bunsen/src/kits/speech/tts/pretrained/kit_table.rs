//! The text-to-speech kits' table.

use alloc::{
    boxed::Box,
    vec,
    vec::Vec,
};

use crate::{
    data::builds::KitFactory,
    errors::BunsenResult,
    kits::speech::tts::{
        qwen3_tts::pretrained::default_qwen3_tts_factory,
        voxcpm::pretrained::default_caramel_factory,
        zonos3::pretrained::default_zonos3_factory,
    },
};

/// Every text-to-speech kit's factory, in the order a listing shows them. A new
/// kit is one entry here.
///
/// # Errors
/// When a kit's factory doesn't build.
pub fn tts_kit_factories() -> BunsenResult<Vec<Box<dyn KitFactory>>> {
    Ok(vec![
        Box::new(default_zonos3_factory()),
        Box::new(default_qwen3_tts_factory()),
        Box::new(default_caramel_factory()),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kits::speech::tts::{
        qwen3_tts::pretrained::QWEN3_TTS_KIT,
        voxcpm::pretrained::VOXCPM_KIT,
        zonos3::pretrained::ZONOS3_KIT,
    };

    /// Each kit is listed once, with rows.
    #[test]
    fn test_kits() {
        let kits = tts_kit_factories().unwrap();
        let names: Vec<&str> = kits.iter().map(|k| k.kit()).collect();
        assert_eq!(names, [ZONOS3_KIT, QWEN3_TTS_KIT, VOXCPM_KIT]);
        for kit in &kits {
            assert!(!kit.rows().unwrap().is_empty(), "{}", kit.kit());
        }
    }
}
