//! # The eval transform, from an image file to a model's input
//!
//! The half of an [`ImageEvalTransformConfig`] that needs the `image` crate
//! (feature `images`), on [`support::images`](crate::support::images): the
//! `image` filter for timm's names ([`try_filter_for`]), a resize by them
//! ([`try_resize_image`]), and the whole transform ([`try_eval_input`], with
//! where the image landed in the input [`try_eval_input_with_geometry`],
//! [`try_load_eval_batch`], and a driver's files one at a time
//! [`try_each_eval_file`]).

use std::path::Path;

use burn::{
    Tensor,
    prelude::Device,
};
use image::{
    DynamicImage,
    imageops::FilterType,
};

use crate::{
    errors::{
        BunsenError,
        BunsenResult,
        ConstraintError,
    },
    kits::images::support::{
        card::ImageModelCard,
        transform::{
            ImageEvalTransformConfig,
            ImageGeometry,
            ImageInterpolation,
        },
    },
    support::images::{
        image_to_f32_tensor,
        resize_image_bicubic_unaliased,
        resize_image_bilinear_unaliased,
        resize_image_exact,
        try_open_image,
    },
};

/// The `image` filter that computes timm's (`PIL`'s) `interpolation`.
///
/// See the [errors convention](crate::errors#convention-try_x-and-x).
///
/// | timm | `image` |
/// |---|---|
/// | `nearest` | `Nearest` |
/// | `bilinear` | `Triangle` |
/// | `bicubic` | `CatmullRom` (the `a = -0.5` cubic) |
/// | `lanczos` | `Lanczos3` |
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for `box` and
/// `hamming`, which `image` does not have, and for
/// [`BilinearUnaliased`](ImageInterpolation::BilinearUnaliased) and
/// [`BicubicUnaliased`](ImageInterpolation::BicubicUnaliased), which are not
/// `image` filters ([`try_resize_image`] resizes with them).
pub fn try_filter_for(interpolation: ImageInterpolation) -> BunsenResult<FilterType> {
    match interpolation {
        ImageInterpolation::Nearest => Ok(FilterType::Nearest),
        ImageInterpolation::Bilinear => Ok(FilterType::Triangle),
        ImageInterpolation::Bicubic => Ok(FilterType::CatmullRom),
        ImageInterpolation::Lanczos => Ok(FilterType::Lanczos3),
        ImageInterpolation::Box
        | ImageInterpolation::Hamming
        | ImageInterpolation::BilinearUnaliased
        | ImageInterpolation::BicubicUnaliased => Err(BunsenError::unsupported(format!(
            "an `image` filter for {}",
            interpolation.timm_name()
        ))),
    }
}

/// Resizes `image` to exactly `size` (`[height, width]`) with timm's
/// `interpolation` (or [`resize_image_bilinear_unaliased`] for
/// [`BilinearUnaliased`](ImageInterpolation::BilinearUnaliased), and
/// [`resize_image_bicubic_unaliased`], to float pixels, for
/// [`BicubicUnaliased`](ImageInterpolation::BicubicUnaliased)); an image
/// already that size is returned as it is, as torchvision's `Resize` and
/// `OpenCV`'s `resize` return it.
///
/// See the [errors convention](crate::errors#convention-try_x-and-x).
///
/// # Errors
/// [`try_filter_for`]'s, for a filter `image` does not have.
pub fn try_resize_image(
    image: &DynamicImage,
    size: [usize; 2],
    interpolation: ImageInterpolation,
) -> BunsenResult<DynamicImage> {
    if [image.height() as usize, image.width() as usize] == size {
        return Ok(image.clone());
    }
    match interpolation {
        ImageInterpolation::BilinearUnaliased => {
            return Ok(resize_image_bilinear_unaliased(image, size));
        }
        ImageInterpolation::BicubicUnaliased => {
            return Ok(resize_image_bicubic_unaliased(image, size));
        }
        _ => {}
    }
    Ok(resize_image_exact(
        image,
        size,
        try_filter_for(interpolation)?,
    ))
}

/// An image as a model's input, through its eval `transform`, as timm's
/// `transforms_imagenet_eval` takes a `PIL` image converted to RGB: resize to
/// [`resize_size`](ImageEvalTransformConfig::resize_size) with the
/// transform's filter, scale to `[0, 1]`, crop (or pad), normalise.
///
/// See the [errors convention](crate::errors#convention-try_x-and-x).
///
/// # Returns
/// The `[channels, height, width]` input, `height` and `width` the
/// transform's [`size`](ImageEvalTransformConfig::size).
///
/// # Errors
/// - [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a
///   transform that does not validate, or an empty image;
/// - [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
///   transform of other than 3 channels (an image is converted to RGB, as timm
///   converts it), or a filter `image` does not have.
pub fn try_eval_input(
    transform: &ImageEvalTransformConfig,
    image: &DynamicImage,
    device: &Device,
) -> BunsenResult<Tensor<3>> {
    try_eval_input_with_geometry(transform, image, device).map(|(input, _)| input)
}

/// [`try_eval_input`], and where the image landed in the input
/// ([`ImageGeometry`]): what maps a detection back to the source image.
///
/// See the [errors convention](crate::errors#convention-try_x-and-x).
///
/// # Returns
/// The `[channels, input_h, input_w]` input (the transform's
/// [`input_size`](ImageEvalTransformConfig::input_size) of the resized
/// image), and its geometry.
///
/// # Errors
/// As [`try_eval_input`].
pub fn try_eval_input_with_geometry(
    transform: &ImageEvalTransformConfig,
    image: &DynamicImage,
    device: &Device,
) -> BunsenResult<(Tensor<3>, ImageGeometry)> {
    transform.try_validate()?;
    if transform.channels != 3 {
        return Err(BunsenError::unsupported(format!(
            "an eval transform of {} channels: images are read as RGB",
            transform.channels
        )));
    }
    let rgb = DynamicImage::ImageRgb8(image.to_rgb8());
    let geometry = transform.try_geometry([rgb.height() as usize, rgb.width() as usize])?;
    let resized = try_resize_image(&rgb, geometry.resized, transform.interpolation)?;
    let chw = image_to_f32_tensor(&resized, device)
        .permute([2, 0, 1])
        .unsqueeze::<4>();
    let input = transform.try_crop_and_normalize(chw)?.squeeze_dim::<3>(0);
    Ok((input, geometry))
}

/// The image file at `path` as a model's input, through its eval
/// `transform`, and where the image landed in it; an error framed with the
/// path.
fn try_eval_file(
    transform: &ImageEvalTransformConfig,
    path: &Path,
    device: &Device,
) -> BunsenResult<(Tensor<3>, ImageGeometry)> {
    try_open_image(path)
        .and_then(|image| try_eval_input_with_geometry(transform, &image, device))
        .map_err(|e| e.context(format!("the eval input of {}", path.display())))
}

/// Each image file at `paths` through `card`'s eval transform and then
/// `each`, alone: a transform that keeps the aspect ratio makes each input
/// its own size.
///
/// A driver's files form: `each` runs its batch driver on the one image.
///
/// See the [errors convention](crate::errors#convention-try_x-and-x).
///
/// # Arguments
/// - `card`: the model's card; its transform makes each input.
/// - `paths`: the image files.
/// - `device`: where the inputs go.
/// - `each`: an image's `[1, channels, height, width]` input and its geometry
///   to its result.
///
/// # Returns
/// One result per path, in order.
///
/// # Errors
/// [`try_open_image`]'s and [`try_eval_input_with_geometry`]'s for a file
/// (framed with its path); `each`'s.
pub fn try_each_eval_file<T>(
    card: &ImageModelCard,
    paths: &[impl AsRef<Path>],
    device: &Device,
    mut each: impl FnMut(Tensor<4>, &ImageGeometry) -> BunsenResult<T>,
) -> BunsenResult<Vec<T>> {
    paths
        .iter()
        .map(|path| {
            let (input, geometry) = try_eval_file(&card.transform, path.as_ref(), device)?;
            each(input.unsqueeze::<4>(), &geometry)
        })
        .collect()
}

/// The image files at `paths` as one batch of a model's input, each through
/// [`try_eval_input`].
///
/// See the [errors convention](crate::errors#convention-try_x-and-x).
///
/// # Returns
/// The `[paths, channels, height, width]` batch.
///
/// # Errors
/// [`try_open_image`]'s for a file, with its path in a frame, and
/// [`try_eval_input`]'s; [`Constraint`](crate::errors::BunsenErrorCategory::Constraint)
/// for no paths.
pub fn try_load_eval_batch(
    transform: &ImageEvalTransformConfig,
    paths: &[impl AsRef<Path>],
    device: &Device,
) -> BunsenResult<Tensor<4>> {
    if paths.is_empty() {
        return Err(ConstraintError::zero_or_empty("try_load_eval_batch", "paths").into());
    }
    let inputs = paths
        .iter()
        .map(|path| try_eval_file(transform, path.as_ref(), device).map(|(input, _)| input))
        .collect::<BunsenResult<Vec<_>>>()?;
    Ok(Tensor::stack(inputs, 0))
}

#[cfg(test)]
mod tests {
    use burn::tensor::TensorData;

    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        kits::images::support::transform::ImageCropMode,
        support::testing::cpu_device,
    };

    /// A pixel's value as torchvision computes it: `u8 / 255`, then
    /// `(x - mean) / std`, in f32.
    fn normalized(
        v: u8,
        mean: f32,
        std: f32,
    ) -> f32 {
        (v as f32 / 255.0 - mean) / std
    }

    /// At the scale size already, the image is not resized, and the input is
    /// the centre crop's pixels, normalised exactly.
    #[test]
    fn test_try_eval_input_crops_and_normalises_exactly() {
        let device = cpu_device();
        let transform = ImageEvalTransformConfig::new()
            .with_size([4, 4])
            .with_crop_pct(0.5);
        // scale 8x8, crop 4x4 at offset 2.
        let pixel = |x: u32, y: u32| image::Rgb([(x * 30) as u8, (y * 30) as u8, (x + y) as u8]);
        let image = DynamicImage::ImageRgb8(image::RgbImage::from_fn(8, 8, pixel));
        let input = try_eval_input(&transform, &image, &device).unwrap();

        let mut want = Vec::new();
        for c in 0..3 {
            for y in 2..6 {
                for x in 2..6 {
                    want.push(normalized(
                        pixel(x, y).0[c],
                        transform.mean[c],
                        transform.std[c],
                    ));
                }
            }
        }
        input
            .to_data()
            .assert_eq(&TensorData::new(want, [3, 4, 4]), true);
    }

    /// A larger image is resized (shorter side to the scale size) and
    /// cropped to the transform's size; grey stays grey.
    #[test]
    fn test_try_eval_input_resizes_to_the_input_size() {
        let device = cpu_device();
        let transform = ImageEvalTransformConfig::new();
        let image =
            DynamicImage::ImageLuma8(image::GrayImage::from_pixel(300, 200, image::Luma([128])));
        let input = try_eval_input(&transform, &image, &device).unwrap();
        assert_eq!(input.dims(), [3, 224, 224]);
        let data = input.to_data();
        let values = data.as_slice::<f32>().unwrap();
        for c in 0..3 {
            let want = normalized(128, transform.mean[c], transform.std[c]);
            let plane = &values[c * 224 * 224..(c + 1) * 224 * 224];
            assert!(plane.iter().all(|v| (v - want).abs() < 1e-6), "channel {c}");
        }
    }

    /// The eval input is RGB: a one-channel transform is `Unsupported`.
    #[test]
    fn test_try_eval_input_rejects_a_non_rgb_transform() {
        let device = cpu_device();
        let transform = ImageEvalTransformConfig::new()
            .with_channels(1)
            .with_mean(vec![0.5])
            .with_std(vec![0.5]);
        let image = DynamicImage::ImageRgb8(image::RgbImage::new(8, 8));
        ErrorMatcher::unsupported()
            .message_contains("1 channels")
            .assert_err(&try_eval_input(&transform, &image, &device));
    }

    /// An image at the size already is not filtered.
    #[test]
    fn test_try_resize_image_keeps_an_image_at_the_size() {
        let image = DynamicImage::ImageRgb8(image::RgbImage::from_fn(4, 3, |x, y| {
            image::Rgb([(x * 60) as u8, (y * 80) as u8, 9])
        }));
        let out = try_resize_image(&image, [3, 4], ImageInterpolation::Bicubic).unwrap();
        assert_eq!(out, image);
    }

    /// `OpenCV`'s `INTER_CUBIC` of the fixture's `[0, 1]` pixels
    /// (`gen_dpt_transform_fixtures.py`: up, down, and up one axis and down
    /// the other) is the unaliased cubic's, overshoots kept: off by at most
    /// `1.8e-7` (an f32 step at 1), held to `1e-6`. Upstream Depth
    /// Anything's whole eval transform (`Resize(lower_bound)` to 28 at a
    /// multiple of 14, normalise in f64) is the `FitMultiple` transform's:
    /// off by at most `1.2e-6`, held to `5e-6`.
    #[cfg(feature = "store")]
    #[test]
    fn test_bicubic_unaliased_is_opencvs() {
        use crate::{
            kits::images::support::transform::ImageFitRule,
            support::testing::{
                ToyFixture,
                testdata,
            },
        };

        let device = cpu_device();
        let fixture = ToyFixture::load_io(testdata!("images/dpt_transform.safetensors"), &device);
        let pixels: Vec<u8> = fixture
            .usizes("image")
            .into_iter()
            .map(|v| v as u8)
            .collect();
        let image = DynamicImage::ImageRgb8(image::RgbImage::from_raw(37, 23, pixels).unwrap());
        let close = |what: &str, got: Tensor<3>, key: &str, tolerance: f32| {
            let want = fixture.io::<3>(key);
            assert_eq!(got.dims(), want.dims(), "{what}");
            let gap: f32 = (got - want).abs().max().into_scalar();
            eprintln!("{what}: off by at most {gap:.2e}");
            assert!(gap <= tolerance, "{what}: {gap}");
        };
        let mut overshoots = false;
        for size @ [h, w] in [[29, 52], [11, 16], [40, 20]] {
            let resized =
                try_resize_image(&image, size, ImageInterpolation::BicubicUnaliased).unwrap();
            assert!(matches!(resized, DynamicImage::ImageRgb32F(_)));
            let got = image_to_f32_tensor(&resized, &device);
            let values = got.to_data().try_to_vec::<f32>().unwrap();
            overshoots |= values.iter().any(|v| !(0.0..=1.0).contains(v));
            close(&format!("{h}x{w}"), got, &format!("bicubic_{h}x{w}"), 1e-6);
        }
        assert!(overshoots, "seeded noise overshoots [0, 1]");

        let transform = ImageEvalTransformConfig::new()
            .with_size([28, 28])
            .with_crop_pct(1.0)
            .with_crop_mode(ImageCropMode::FitMultiple {
                multiple: 14,
                rule: ImageFitRule::LowerBound,
            })
            .with_interpolation(ImageInterpolation::BicubicUnaliased);
        let (input, geometry) = try_eval_input_with_geometry(&transform, &image, &device).unwrap();
        assert_eq!((geometry.resized, geometry.offset), ([28, 42], [0, 0]));
        close("the eval input", input, "eval_28", 5e-6);
    }

    /// The resizer has no `Box` or `Hamming` filter: each is `Unsupported`,
    /// named by its timm name.
    #[test]
    fn test_try_filter_for_rejects_box_and_hamming() {
        for f in [ImageInterpolation::Box, ImageInterpolation::Hamming] {
            ErrorMatcher::unsupported()
                .message_contains(f.timm_name())
                .assert_err(&try_filter_for(f));
        }
    }

    /// The open test photos, each a different size and aspect, through the
    /// default transform: one `[6, 3, 224, 224]` batch of finite values.
    #[test]
    fn test_the_test_images_transform() {
        let device = cpu_device();
        let paths: Vec<_> = bunsen_test_images::ALL.iter().map(|i| i.path()).collect();
        let batch = try_load_eval_batch(&ImageEvalTransformConfig::new(), &paths, &device).unwrap();
        assert_eq!(batch.dims(), [6, 3, 224, 224]);
        let values = batch
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .unwrap();
        assert!(values.iter().all(|v| v.is_finite()));
    }

    /// Each file runs alone, at its own input size, with its own geometry,
    /// in order; a bad file names its path, and `each`'s error passes
    /// through.
    #[test]
    fn test_try_each_eval_file() {
        let device = cpu_device();
        let temp_dir = tempfile::tempdir().unwrap();
        let paths: Vec<_> = [(30u32, 20u32), (20, 45)]
            .iter()
            .enumerate()
            .map(|(i, &(w, h))| {
                let path = temp_dir.path().join(format!("{i}.png"));
                image::RgbImage::from_pixel(w, h, image::Rgb([i as u8, 0, 0]))
                    .save(&path)
                    .unwrap();
                path
            })
            .collect();
        let card = ImageModelCard::new(
            ImageEvalTransformConfig::new()
                .with_size([32, 32])
                .with_crop_pct(1.0)
                .with_crop_mode(ImageCropMode::Letterbox)
                .with_pad_fill(Some(vec![0.5; 3]))
                .with_pad_multiple(Some(8)),
        );
        let seen = try_each_eval_file(&card, &paths, &device, |input, geometry| {
            assert_eq!(input.dims()[2..], geometry.input);
            Ok((input.dims()[0], geometry.source))
        })
        .unwrap();
        assert_eq!(seen, vec![(1, [20, 30]), (1, [45, 20])]);

        let missing = [temp_dir.path().join("missing.png")];
        ErrorMatcher::absent()
            .frame_contains("missing.png")
            .assert_err(&try_each_eval_file(&card, &missing, &device, |_, _| Ok(())));
        ErrorMatcher::unsupported()
            .message_contains("each")
            .assert_err(&try_each_eval_file(&card, &paths, &device, |_, _| {
                Err::<(), _>(BunsenError::unsupported("each"))
            }));
    }

    /// Files to a batch; a bad file names its path.
    #[test]
    fn test_try_load_eval_batch() {
        let device = cpu_device();
        let temp_dir = tempfile::tempdir().unwrap();
        let paths: Vec<_> = (0..2)
            .map(|i| {
                let path = temp_dir.path().join(format!("{i}.png"));
                image::RgbImage::from_pixel(10 + i, 12, image::Rgb([i as u8, 0, 0]))
                    .save(&path)
                    .unwrap();
                path
            })
            .collect();
        let transform = ImageEvalTransformConfig::new().with_size([8, 8]);
        let batch = try_load_eval_batch(&transform, &paths, &device).unwrap();
        assert_eq!(batch.dims(), [2, 3, 8, 8]);

        let missing = [temp_dir.path().join("missing.png")];
        ErrorMatcher::absent()
            .frame_contains("missing.png")
            .assert_err(&try_load_eval_batch(&transform, &missing, &device));
    }
}
