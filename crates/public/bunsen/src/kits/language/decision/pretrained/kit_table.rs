//! The decision kits' table.

use alloc::{
    boxed::Box,
    vec,
    vec::Vec,
};

use crate::{
    data::builds::KitFactory,
    errors::BunsenResult,
    kits::language::decision::laya::pretrained::default_laya_factory,
};

/// Every decision kit's factory, in the order a listing shows them. A new kit
/// is one entry here.
///
/// # Errors
/// When a kit's factory doesn't build.
pub fn decision_kit_factories() -> BunsenResult<Vec<Box<dyn KitFactory>>> {
    Ok(vec![Box::new(default_laya_factory()?)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kits::language::decision::laya::pretrained::LAYA_KIT;

    /// The kit is listed, with rows.
    #[test]
    fn test_kits() {
        let kits = decision_kit_factories().unwrap();
        let names: Vec<&str> = kits.iter().map(|k| k.kit()).collect();
        assert_eq!(names, [LAYA_KIT]);
        assert!(!kits[0].rows().unwrap().is_empty());
    }
}
