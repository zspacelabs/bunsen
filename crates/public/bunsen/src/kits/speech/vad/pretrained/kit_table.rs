//! The voice activity kits' table.

use alloc::{
    boxed::Box,
    vec,
    vec::Vec,
};

use crate::{
    data::builds::KitFactory,
    errors::BunsenResult,
    kits::speech::vad::silero_vad::pretrained::default_silero_factory,
};

/// Every voice activity kit's factory, in the order a listing shows them. A new
/// kit is one entry here.
///
/// # Errors
/// When a kit's factory doesn't build.
pub fn vad_kit_factories() -> BunsenResult<Vec<Box<dyn KitFactory>>> {
    Ok(vec![Box::new(default_silero_factory()?)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kits::speech::vad::silero_vad::pretrained::SILERO_KIT;

    /// The kit is listed, with rows.
    #[test]
    fn test_kits() {
        let kits = vad_kit_factories().unwrap();
        let names: Vec<&str> = kits.iter().map(|k| k.kit()).collect();
        assert_eq!(names, [SILERO_KIT]);
        assert!(!kits[0].rows().unwrap().is_empty());
    }
}
