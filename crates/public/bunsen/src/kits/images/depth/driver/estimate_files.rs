//! Image files through a depth model, to their depth maps.

use std::path::Path;

use burn::prelude::Device;

use super::{
    DepthMap,
    try_estimate_depth,
};
use crate::{
    errors::BunsenResult,
    kits::images::support::{
        card::ImageModelCard,
        dense::ImageDensePredictor,
        eval::try_each_eval_file,
    },
};

/// The depth map of each image file at `paths`, through `card`'s eval
/// transform and `model`, at each source's size.
///
/// Each image runs alone: a transform that keeps the aspect ratio makes each
/// input its own size.
///
/// See the [errors convention](crate::errors#convention-try_x-and-x).
///
/// # Returns
/// One map per path, in order.
///
/// # Errors
/// [`try_each_eval_file`]'s for a file (framed with its path);
/// [`try_estimate_depth`]'s.
pub fn try_estimate_depth_files(
    model: &dyn ImageDensePredictor,
    card: &ImageModelCard,
    paths: &[impl AsRef<Path>],
    device: &Device,
) -> BunsenResult<Vec<DepthMap>> {
    try_each_eval_file(card, paths, device, |input, geometry| {
        let mut maps = try_estimate_depth(model, card, input, core::slice::from_ref(geometry))?;
        Ok(maps.pop().expect("one map per image"))
    })
}

#[cfg(test)]
mod tests {
    use serial_test::serial;

    use super::*;
    use crate::{
        kits::images::{
            depth::driver::testing::{
                toy_depth_model,
                toy_depth_model_card,
            },
            support::testing::write_toy_images,
        },
        support::testing::cpu_device,
    };

    /// Each file is stretched to the input; its map has its size.
    #[test]
    #[serial]
    fn test_estimate_depth_files() {
        let device = cpu_device();
        let (model, card) = (toy_depth_model(), toy_depth_model_card());
        let dir = tempfile::tempdir().unwrap();
        let paths = write_toy_images(dir.path(), &[(30, 20), (20, 45)]);
        let maps = try_estimate_depth_files(&model, &card, &paths, &device).unwrap();
        assert_eq!(maps.len(), 2);
        assert_eq!(maps[0].size(), [20, 30]);
        assert_eq!(maps[1].size(), [45, 20]);
        for map in &maps {
            assert!(map.values().iter().all(|&v| v > 0.0));
        }
    }
}
