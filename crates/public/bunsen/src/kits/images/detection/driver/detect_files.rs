//! Image files through a detector, to their detections.

use std::path::Path;

use burn::prelude::Device;

use super::{
    Detection,
    try_detect,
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

/// The detections in each image file at `paths`, through `card`'s eval
/// transform and `model`, in source pixels, named by the card's labels; a
/// segmenter's masks mapped to source pixels too
/// ([`InstanceMask::to_source`](super::InstanceMask::to_source)).
///
/// Each image runs alone: a letterbox that pads to a stride multiple makes
/// each input its own size.
///
/// See the [errors convention](crate::errors#convention-try_x-and-x).
///
/// # Returns
/// One list per path, in order, best detection first.
///
/// # Errors
/// [`try_open_image`]'s and the transform's for a file (framed with its
/// path); [`try_detect`]'s.
pub fn try_detect_files(
    model: &dyn ImageDensePredictor,
    card: &ImageModelCard,
    paths: &[impl AsRef<Path>],
    device: &Device,
) -> BunsenResult<Vec<Vec<Detection>>> {
    paths
        .iter()
        .map(|path| {
            let path = path.as_ref();
            let (input, geometry) = try_open_image(path)
                .and_then(|image| try_eval_input_with_geometry(&card.transform, &image, device))
                .map_err(|e| e.context(format!("the eval input of {}", path.display())))?;
            let mut detections = try_detect(
                model,
                card,
                input.unsqueeze::<4>(),
                core::slice::from_ref(&geometry),
            )?;
            let mut detections = detections.pop().unwrap_or_default();
            for mask in detections.iter_mut().filter_map(|d| d.mask.as_mut()) {
                *mask = mask.to_source(&geometry);
            }
            Ok(detections)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use serial_test::serial;

    use super::*;
    use crate::{
        kits::images::detection::driver::testing::{
            toy_detector,
            toy_detector_card,
            toy_segmenter,
            toy_segmenter_card,
        },
        support::testing::cpu_device,
    };

    /// Writes a PNG of each `(width, height)` in `dir`.
    fn write_images(
        dir: &Path,
        sizes: &[(u32, u32)],
    ) -> Vec<std::path::PathBuf> {
        sizes
            .iter()
            .enumerate()
            .map(|(i, &(w, h))| {
                let path = dir.join(format!("{i}.png"));
                image::RgbImage::from_fn(w, h, |x, y| {
                    image::Rgb([(x * 7) as u8, (y * 5) as u8, 90])
                })
                .save(&path)
                .unwrap();
                path
            })
            .collect()
    }

    /// Each file runs at its own letterboxed size; its boxes are in its own
    /// pixels, inside the image.
    #[test]
    #[serial]
    fn test_detect_files() {
        let device = cpu_device();
        let (model, card) = (toy_detector(), toy_detector_card());
        let dir = tempfile::tempdir().unwrap();
        let sizes = [(30u32, 20u32), (20, 45)];
        let paths = write_images(dir.path(), &sizes);
        let detections = try_detect_files(&model, &card, &paths, &device).unwrap();
        assert_eq!(detections.len(), 2);
        for (found, &(w, h)) in detections.iter().zip(&sizes) {
            assert!(!found.is_empty());
            for d in found {
                let [x1, y1, x2, y2] = d.xyxy;
                assert!(0.0 <= x1 && x1 <= x2 && x2 <= w as f32, "{d:?} in {w}x{h}");
                assert!(0.0 <= y1 && y1 <= y2 && y2 <= h as f32, "{d:?} in {w}x{h}");
            }
            assert!(found.windows(2).all(|p| p[0].score >= p[1].score));
        }
    }

    /// A segmenter's masks come back in each image's own pixels: the image's
    /// frame, every set pixel inside (within a pixel of) its box.
    #[test]
    #[serial]
    fn test_detect_files_masks_in_source_pixels() {
        let device = cpu_device();
        let (model, card) = (toy_segmenter(), toy_segmenter_card());
        let dir = tempfile::tempdir().unwrap();
        let sizes = [(30u32, 20u32), (20, 45)];
        let paths = write_images(dir.path(), &sizes);
        let detections = try_detect_files(&model, &card, &paths, &device).unwrap();
        let mut masked = 0;
        for (found, &(w, h)) in detections.iter().zip(&sizes) {
            for d in found {
                let mask = d.mask.as_ref().expect("a segmenter's detection has a mask");
                assert_eq!(mask.frame, [h as usize, w as usize]);
                let [x1, y1, x2, y2] = d.xyxy;
                for y in 0..h as usize {
                    for x in 0..w as usize {
                        if mask.get(y, x) {
                            let (fx, fy) = (x as f32, y as f32);
                            assert!(
                                x1 - 1.0 <= fx && fx < x2 + 1.0 && y1 - 1.0 <= fy && fy < y2 + 1.0,
                                "({y}, {x}) outside {:?}",
                                d.xyxy
                            );
                        }
                    }
                }
                masked += usize::from(!mask.is_empty());
            }
        }
        assert!(masked > 0, "the toy masks something");
    }
}
