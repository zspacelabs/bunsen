//! The frame-source seam, and a source's frames as model inputs.

use burn::{
    Tensor,
    prelude::Device,
};
use image::{
    DynamicImage,
    RgbImage,
};

use crate::{
    errors::BunsenResult,
    kits::images::support::{
        eval::try_eval_input_with_geometry,
        transform::{
            ImageEvalTransformConfig,
            ImageGeometry,
        },
    },
};

/// A video's frames, decoded to 8-bit RGB, in order, one at a time: the seam
/// a video driver reads ([`ImageFileFrames`](super::ImageFileFrames),
/// [`ImageTensorFrames`](super::ImageTensorFrames), and with the `ffmpeg`
/// feature `FfmpegFrames`, a video file or a camera).
///
/// A frame that cannot be read is an error in its place, never skipped; the
/// consumer decides whether to go on. The module's
/// [evolution contract](super#evolution-contract) says what every source
/// keeps to.
pub trait ImageFrameSource: Iterator<Item = BunsenResult<RgbImage>> {
    /// The count of frames left to read, when the source knows it; `None`
    /// for one that does not (a live camera).
    ///
    /// The default is the [`size_hint`](Iterator::size_hint)'s, when it is
    /// exact.
    fn frames_left(&self) -> Option<usize> {
        match self.size_hint() {
            (low, Some(high)) if low == high => Some(low),
            _ => None,
        }
    }

    /// The frames a second the source's frames were made at, when it knows:
    /// a video file's, as `ffmpeg` reads its stream, or the rate a camera
    /// captures at. `None` by default: image files and a pixel tensor carry
    /// no clock.
    fn frame_rate(&self) -> Option<f64> {
        None
    }

    /// The source's frames through `transform`, each to its model input and
    /// its geometry, as
    /// [`try_eval_input_with_geometry`](crate::kits::images::support::eval::try_eval_input_with_geometry)
    /// makes one image's, on `device`.
    fn eval_inputs(
        self,
        transform: &ImageEvalTransformConfig,
        device: &Device,
    ) -> ImageEvalFrames<Self>
    where
        Self: Sized,
    {
        ImageEvalFrames {
            source: self,
            transform: transform.clone(),
            device: device.clone(),
            index: 0,
        }
    }
}

impl<S: ImageFrameSource + ?Sized> ImageFrameSource for Box<S> {
    fn frames_left(&self) -> Option<usize> {
        (**self).frames_left()
    }

    fn frame_rate(&self) -> Option<f64> {
        (**self).frame_rate()
    }
}

/// A frame source's frames through an eval transform, one at a time
/// ([`ImageFrameSource::eval_inputs`]): for each frame, its
/// `[channels, height, width]` model input and its [`ImageGeometry`], as
/// [`try_eval_input_with_geometry`] makes one image's.
///
/// A transform that keeps the aspect ratio makes each frame's input of its
/// own frame's size; a video's frames share one.
///
/// # Errors
/// Each item: the source's error for its frame, or
/// [`try_eval_input_with_geometry`]'s; either framed with the frame's index,
/// from 0.
#[derive(Debug)]
pub struct ImageEvalFrames<S> {
    source: S,
    transform: ImageEvalTransformConfig,
    device: Device,
    index: usize,
}

impl<S> ImageEvalFrames<S> {
    /// The frame source.
    pub fn source(&self) -> &S {
        &self.source
    }

    /// The eval transform each frame goes through.
    pub fn transform(&self) -> &ImageEvalTransformConfig {
        &self.transform
    }
}

impl<S: ImageFrameSource> Iterator for ImageEvalFrames<S> {
    type Item = BunsenResult<(Tensor<3>, ImageGeometry)>;

    fn next(&mut self) -> Option<Self::Item> {
        let frame = self.source.next()?;
        let index = self.index;
        self.index += 1;
        Some(
            frame
                .and_then(|frame| {
                    try_eval_input_with_geometry(
                        &self.transform,
                        &DynamicImage::ImageRgb8(frame),
                        &self.device,
                    )
                })
                .map_err(|e| e.context(format!("the eval input of frame {index}"))),
        )
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.source.size_hint()
    }
}

impl<S: ImageFrameSource + ExactSizeIterator> ExactSizeIterator for ImageEvalFrames<S> {}

#[cfg(test)]
mod tests {
    use image::Rgb;

    use super::*;
    use crate::{
        errors::{
            BunsenError,
            testing::ErrorMatcher,
        },
        kits::images::support::{
            card::ImageModelCard,
            eval::try_each_eval_file,
            frames::{
                ImageFileFrames,
                ImageTensorFrames,
            },
            testing::{
                toy_letterbox_transform,
                write_toy_images,
            },
            transform::{
                ImageCropMode,
                ImageFitRule,
                ImageInterpolation,
            },
        },
        support::{
            images::{
                image_to_f32_tensor,
                try_open_image,
            },
            testing::cpu_device,
        },
    };

    /// A source of frames and errors, of no known length.
    struct UnsizedFrames(std::vec::IntoIter<BunsenResult<RgbImage>>);

    impl Iterator for UnsizedFrames {
        type Item = BunsenResult<RgbImage>;

        fn next(&mut self) -> Option<Self::Item> {
            self.0.next()
        }
    }

    impl ImageFrameSource for UnsizedFrames {}

    /// A `[height, width]` frame of a gradient, `seed` in blue.
    fn frame(
        [height, width]: [u32; 2],
        seed: u8,
    ) -> RgbImage {
        RgbImage::from_fn(width, height, |x, y| {
            Rgb([(x * 11) as u8, (y * 13) as u8, seed])
        })
    }

    /// A transform that keeps the aspect ratio: a multiple of 8 near 16, as
    /// Depth Anything's fits a multiple of 14.
    fn fit_transform() -> ImageEvalTransformConfig {
        ImageEvalTransformConfig::new()
            .with_size([16, 16])
            .with_crop_pct(1.0)
            .with_crop_mode(ImageCropMode::FitMultiple {
                multiple: 8,
                rule: ImageFitRule::LowerBound,
            })
            .with_interpolation(ImageInterpolation::BicubicUnaliased)
    }

    /// Each frame's input and geometry are the single-image path's, and the
    /// image drivers' files path's, value for value; mixed sizes keep their
    /// own geometries.
    #[test]
    fn test_eval_inputs_match_the_single_image_path() {
        let device = cpu_device();
        let dir = tempfile::tempdir().unwrap();
        let paths = write_toy_images(dir.path(), &[(30, 20), (20, 45), (30, 20)]);
        for transform in [fit_transform(), toy_letterbox_transform()] {
            let source = ImageFileFrames::try_from_paths(&paths).unwrap();
            let inputs = source.eval_inputs(&transform, &device);
            assert_eq!(inputs.len(), 3);
            let inputs: Vec<_> = inputs.collect::<BunsenResult<_>>().unwrap();
            let card = ImageModelCard::new(transform.clone());
            let files = try_each_eval_file(&card, &paths, &device, |input, geometry| {
                Ok((input, geometry.clone()))
            })
            .unwrap();
            for ((input, geometry), (file_input, file_geometry)) in inputs.iter().zip(files) {
                assert_eq!(*geometry, file_geometry);
                input
                    .to_data()
                    .assert_eq(&file_input.squeeze_dim::<3>(0).to_data(), true);
            }
            for ((input, geometry), path) in inputs.into_iter().zip(&paths) {
                let image = try_open_image(path).unwrap();
                let (want, want_geometry) =
                    try_eval_input_with_geometry(&transform, &image, &device).unwrap();
                assert_eq!(geometry, want_geometry);
                assert_eq!(input.dims()[1..], geometry.input);
                input.to_data().assert_eq(&want.to_data(), true);
            }
        }

        let sizes: Vec<_> = ImageFileFrames::try_from_paths(&paths)
            .unwrap()
            .eval_inputs(&fit_transform(), &device)
            .map(|item| item.unwrap().1)
            .map(|g| (g.source, g.input))
            .collect();
        assert_eq!(
            sizes,
            vec![
                ([20, 30], [16, 24]),
                ([45, 20], [32, 16]),
                ([20, 30], [16, 24])
            ]
        );
    }

    /// The tensor source's frames, through the transform, are the frames'
    /// own inputs.
    #[test]
    fn test_eval_inputs_of_a_tensor_source() {
        let device = cpu_device();
        let frames = [frame([12, 20], 1), frame([12, 20], 2)];
        let pixels = Tensor::stack(
            frames
                .iter()
                .map(|f| {
                    image_to_f32_tensor(&DynamicImage::ImageRgb8(f.clone()), &device)
                        .permute([2, 0, 1])
                })
                .collect(),
            0,
        );
        let transform = fit_transform();
        let source = ImageTensorFrames::try_new(pixels).unwrap();
        for ((input, geometry), frame) in source
            .eval_inputs(&transform, &device)
            .map(Result::unwrap)
            .zip(frames)
        {
            let (want, want_geometry) =
                try_eval_input_with_geometry(&transform, &DynamicImage::ImageRgb8(frame), &device)
                    .unwrap();
            assert_eq!(geometry, want_geometry);
            input.to_data().assert_eq(&want.to_data(), true);
        }
    }

    /// A frame's error stays in its place, framed with its index; the next
    /// frame still reads. A transform's error is framed the same way.
    #[test]
    fn test_eval_inputs_frame_errors_with_their_index() {
        let device = cpu_device();
        let transform = fit_transform();
        let source = UnsizedFrames(
            vec![
                Ok(frame([8, 8], 0)),
                Err(BunsenError::malformed("a bad frame")),
                Ok(frame([8, 8], 2)),
            ]
            .into_iter(),
        );
        assert_eq!(source.frames_left(), None);
        let items: Vec<_> = source.eval_inputs(&transform, &device).collect();
        assert_eq!(items.len(), 3);
        assert!(items[0].is_ok() && items[2].is_ok());
        ErrorMatcher::malformed()
            .message_contains("a bad frame")
            .frame_contains("frame 1")
            .assert_err(&items[1]);

        let grey = ImageEvalTransformConfig::new()
            .with_channels(1)
            .with_mean(vec![0.5])
            .with_std(vec![0.5]);
        let source = UnsizedFrames(vec![Ok(frame([8, 8], 0))].into_iter());
        ErrorMatcher::unsupported()
            .frame_contains("frame 0")
            .assert_err(&source.eval_inputs(&grey, &device).next().unwrap());
    }

    /// A boxed source is a source: picked at run time, its count still known.
    #[test]
    fn test_a_boxed_source() {
        let device = cpu_device();
        let dir = tempfile::tempdir().unwrap();
        let paths = write_toy_images(dir.path(), &[(8, 8), (8, 8)]);
        let pixels = Tensor::<4>::zeros([3, 3, 4, 4], &device);
        let sources: Vec<Box<dyn ImageFrameSource>> = vec![
            Box::new(ImageFileFrames::try_from_paths(&paths).unwrap()),
            Box::new(ImageTensorFrames::try_new(pixels).unwrap()),
        ];
        let mut counts = Vec::new();
        for mut source in sources {
            let before = source.frames_left();
            source.next().unwrap().unwrap();
            counts.push((before, source.frames_left()));
            let rest = source.eval_inputs(&fit_transform(), &device).count();
            counts.push((Some(rest), None));
        }
        assert_eq!(
            counts,
            vec![
                (Some(2), Some(1)),
                (Some(1), None),
                (Some(3), Some(2)),
                (Some(2), None)
            ]
        );
    }
}
