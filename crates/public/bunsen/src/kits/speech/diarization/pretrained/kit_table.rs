//! The diarization kits' table.

use alloc::{
    boxed::Box,
    vec,
    vec::Vec,
};

use crate::{
    data::builds::KitFactory,
    errors::BunsenResult,
    kits::speech::diarization::sortformer::pretrained::default_sortformer_factory,
};

/// Every diarization kit's factory, in the order a listing shows them. A new
/// kit is one entry here.
///
/// # Errors
/// When a kit's factory doesn't build.
pub fn diarizer_kit_factories() -> BunsenResult<Vec<Box<dyn KitFactory>>> {
    Ok(vec![Box::new(default_sortformer_factory()?)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kits::speech::diarization::sortformer::pretrained::SORTFORMER_KIT;

    /// Each kit is listed once, with rows.
    #[test]
    fn test_kits() {
        let kits = diarizer_kit_factories().unwrap();
        let names: Vec<&str> = kits.iter().map(|k| k.kit()).collect();
        assert_eq!(names, [SORTFORMER_KIT]);
        for kit in &kits {
            assert!(!kit.rows().unwrap().is_empty(), "{}", kit.kit());
        }
    }
}
