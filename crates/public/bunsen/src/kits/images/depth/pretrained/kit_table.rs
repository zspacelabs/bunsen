//! The depth estimation kits' table.

use alloc::{
    boxed::Box,
    vec,
    vec::Vec,
};

use crate::{
    errors::BunsenResult,
    kits::images::{
        depth::{
            depth_anything::pretrained::default_depth_anything_factory,
            yolo::pretrained::default_yolo_depth_factory,
        },
        support::pretrained::DensePredictorKitFactory,
    },
};

/// Every depth estimation kit's factory, in the order a listing shows them. A
/// new kit is one entry here.
///
/// # Errors
/// When a kit's factory doesn't build.
pub fn depth_kit_factories() -> BunsenResult<Vec<Box<dyn DensePredictorKitFactory>>> {
    Ok(vec![
        Box::new(default_yolo_depth_factory()),
        Box::new(default_depth_anything_factory()),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kits::images::{
        depth::yolo::pretrained::DEFAULT_YOLO_DEPTH_MODEL,
        support::pretrained::dense_kit_for,
    };

    /// The default loads through the table's kit, which lists it.
    #[test]
    fn test_the_default_is_listed() {
        let kits = depth_kit_factories().unwrap();
        let kit = dense_kit_for(&kits, DEFAULT_YOLO_DEPTH_MODEL);
        assert!(
            kit.rows()
                .unwrap()
                .iter()
                .any(|(id, _)| id.ends_with(DEFAULT_YOLO_DEPTH_MODEL))
        );
    }
}
