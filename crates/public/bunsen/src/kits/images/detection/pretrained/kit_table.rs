//! The detection kits' table.

use alloc::{
    boxed::Box,
    vec,
    vec::Vec,
};

use crate::{
    errors::BunsenResult,
    kits::images::{
        detection::yolo::pretrained::default_yolo_det_factory,
        support::pretrained::DensePredictorKitFactory,
    },
};

/// Every detection kit's factory, in the order a listing shows them. A new kit
/// is one entry here.
///
/// # Errors
/// When a kit's factory doesn't build.
pub fn detector_kit_factories() -> BunsenResult<Vec<Box<dyn DensePredictorKitFactory>>> {
    Ok(vec![Box::new(default_yolo_det_factory()?)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kits::images::{
        detection::yolo::pretrained::DEFAULT_YOLO_DET_MODEL,
        support::pretrained::dense_kit_for,
    };

    /// The default loads through the table's kit, which lists it.
    #[test]
    fn test_the_default_is_listed() {
        let kits = detector_kit_factories().unwrap();
        let kit = dense_kit_for(&kits, DEFAULT_YOLO_DET_MODEL);
        assert!(
            kit.rows()
                .unwrap()
                .iter()
                .any(|(id, _)| id.ends_with(DEFAULT_YOLO_DET_MODEL))
        );
    }
}
