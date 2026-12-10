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
        eval::try_eval_input_with_geometry,
    },
    support::images::try_open_image,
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
/// [`try_open_image`]'s and the transform's for a file (framed with its
/// path); [`try_estimate_depth`]'s.
pub fn try_estimate_depth_files(
    model: &dyn ImageDensePredictor,
    card: &ImageModelCard,
    paths: &[impl AsRef<Path>],
    device: &Device,
) -> BunsenResult<Vec<DepthMap>> {
    paths
        .iter()
        .map(|path| {
            let path = path.as_ref();
            let (input, geometry) = try_open_image(path)
                .and_then(|image| try_eval_input_with_geometry(&card.transform, &image, device))
                .map_err(|e| e.context(format!("the eval input of {}", path.display())))?;
            let mut maps = try_estimate_depth(
                model,
                card,
                input.unsqueeze::<4>(),
                core::slice::from_ref(&geometry),
            )?;
            Ok(maps.pop().expect("one map per image"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use serial_test::serial;

    use super::*;
    use crate::{
        kits::images::depth::driver::testing::{
            toy_depth_model,
            toy_depth_model_card,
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
        let paths: Vec<_> = [(30u32, 20u32), (20, 45)]
            .iter()
            .enumerate()
            .map(|(i, &(w, h))| {
                let path = dir.path().join(format!("{i}.png"));
                image::RgbImage::from_fn(w, h, |x, y| {
                    image::Rgb([(x * 7) as u8, (y * 5) as u8, 90])
                })
                .save(&path)
                .unwrap();
                path
            })
            .collect();
        let maps = try_estimate_depth_files(&model, &card, &paths, &device).unwrap();
        assert_eq!(maps.len(), 2);
        assert_eq!(maps[0].size, [20, 30]);
        assert_eq!(maps[1].size, [45, 20]);
        for map in &maps {
            assert!(map.values.iter().all(|&v| v > 0.0));
        }
    }
}
