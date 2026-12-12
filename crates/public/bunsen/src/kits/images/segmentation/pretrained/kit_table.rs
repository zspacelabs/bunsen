//! The semantic segmentation kits' table.

use alloc::{
    boxed::Box,
    vec,
    vec::Vec,
};

use crate::{
    errors::BunsenResult,
    kits::images::{
        segmentation::yolo::pretrained::default_yolo_sem_factory,
        support::pretrained::DensePredictorKitFactory,
    },
};

/// Every semantic segmentation kit's factory, in the order a listing shows
/// them. A new kit is one entry here.
///
/// # Errors
/// When a kit's factory doesn't build.
pub fn segmenter_kit_factories() -> BunsenResult<Vec<Box<dyn DensePredictorKitFactory>>> {
    Ok(vec![Box::new(default_yolo_sem_factory()?)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kits::images::{
        segmentation::yolo::pretrained::DEFAULT_YOLO_SEM_MODEL,
        support::pretrained::dense_kit_for,
    };

    /// The default loads through the table's kit, which lists it.
    #[test]
    fn test_the_default_is_listed() {
        let kits = segmenter_kit_factories().unwrap();
        let kit = dense_kit_for(&kits, DEFAULT_YOLO_SEM_MODEL);
        assert!(
            kit.rows()
                .unwrap()
                .iter()
                .any(|(id, _)| id.ends_with(DEFAULT_YOLO_SEM_MODEL))
        );
    }
}
