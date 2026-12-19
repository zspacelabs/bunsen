//! An in-memory pixel tensor as a video's frames.

use burn::Tensor;
use image::{
    DynamicImage,
    Rgb32FImage,
    RgbImage,
};

use super::ImageFrameSource;
use crate::{
    contracts::{
        ShapeContract,
        shape_contract,
    },
    errors::{
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        ConstraintError,
        ForeignResultExt,
    },
};

/// The pixel tensor's shape: RGB frames.
static PIXELS_CONTRACT: ShapeContract = shape_contract!["frames", "channels", "height", "width"];

/// An in-memory `[frames, 3, height, width]` tensor of `[0, 1]` RGB pixels as
/// a video's frames, read to the host one frame at a time.
///
/// The layout and range are a stack of
/// [`image_to_f32_tensor`](crate::support::images::image_to_f32_tensor)'s
/// pixels, permuted to channels first. Each frame becomes 8-bit as `image`
/// converts float pixels: clamped to `[0, 1]`, times 255, rounded; which is
/// what the eval transform does to a float image, so a frame through
/// [`eval_inputs`](ImageFrameSource::eval_inputs) is the tensor's own frame
/// through the transform.
///
/// An [`ImageFrameSource`] of a known length.
///
/// # Errors
/// Each item:
/// [`Invariant`](crate::errors::BunsenErrorCategory::Invariant) when the
/// backend's data does not read as `f32`.
#[derive(Debug, Clone)]
pub struct ImageTensorFrames {
    pixels: Tensor<4>,
    frames: usize,
    size: [usize; 2],
    next: usize,
}

impl ImageTensorFrames {
    /// The frames of a `[frames, 3, height, width]` tensor of `[0, 1]`
    /// pixels.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for
    /// other than 3 channels (a
    /// [`ValueMismatch`](crate::errors::ValueMismatch) cause), or a
    /// [`ConstraintError`] on `pixels` for no frames, or frames of no pixels.
    pub fn try_new(pixels: Tensor<4>) -> BunsenResult<Self> {
        let [frames, height, width] = PIXELS_CONTRACT.try_unpack_shape(
            &pixels.dims(),
            &["frames", "height", "width"],
            &[("channels", 3)],
        )?;
        if frames == 0 || height == 0 || width == 0 {
            return Err(ConstraintError::zero_or_empty("ImageTensorFrames", "pixels").into());
        }
        Ok(Self {
            pixels,
            frames,
            size: [height, width],
            next: 0,
        })
    }

    /// The frames' `[height, width]`.
    pub fn frame_size(&self) -> [usize; 2] {
        self.size
    }

    /// Frame `index`, decoded to 8-bit RGB.
    fn try_frame(
        &self,
        index: usize,
    ) -> BunsenResult<RgbImage> {
        let [height, width] = self.size;
        let values = self
            .pixels
            .clone()
            .narrow(0, index, 1)
            .squeeze_dim::<3>(0)
            .permute([1, 2, 0])
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .or_category(BunsenErrorCategory::Invariant, "reading a frame's pixels")?;
        let image =
            Rgb32FImage::from_raw(width as u32, height as u32, values).ok_or_else(|| {
                BunsenError::invariant("a frame's pixels are not its height x width x 3")
            })?;
        Ok(DynamicImage::ImageRgb32F(image).into_rgb8())
    }
}

impl Iterator for ImageTensorFrames {
    type Item = BunsenResult<RgbImage>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next == self.frames {
            return None;
        }
        let index = self.next;
        self.next += 1;
        Some(self.try_frame(index))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.frames - self.next;
        (left, Some(left))
    }
}

impl ExactSizeIterator for ImageTensorFrames {}

impl ImageFrameSource for ImageTensorFrames {}

#[cfg(test)]
mod tests {
    use burn::tensor::TensorData;
    use image::Rgb;

    use super::*;
    use crate::{
        errors::{
            ValueMismatch,
            testing::ErrorMatcher,
        },
        support::{
            images::image_to_f32_tensor,
            testing::cpu_device,
        },
    };

    /// Frames to a `[frames, 3, height, width]` tensor, as the type's docs
    /// say: each through `image_to_f32_tensor`, channels first.
    fn pixels_of(frames: &[RgbImage]) -> Tensor<4> {
        let device = cpu_device();
        Tensor::stack(
            frames
                .iter()
                .map(|f| {
                    image_to_f32_tensor(&DynamicImage::ImageRgb8(f.clone()), &device)
                        .permute([2, 0, 1])
                })
                .collect(),
            0,
        )
    }

    /// Frames to a tensor and back are the frames, bit for bit, in order.
    #[test]
    fn test_round_trip() {
        let frames: Vec<_> = (0..4u8)
            .map(|t| {
                RgbImage::from_fn(7, 5, |x, y| {
                    Rgb([(x * 36) as u8, (y * 60 + t as u32) as u8, 255 - t * 50])
                })
            })
            .collect();
        let source = ImageTensorFrames::try_new(pixels_of(&frames)).unwrap();
        assert_eq!(source.frame_size(), [5, 7]);
        assert_eq!(source.frames_left(), Some(4));
        let read: Vec<_> = source.map(Result::unwrap).collect();
        assert_eq!(read, frames);
    }

    /// Values between levels round to the nearest; out of `[0, 1]`, they
    /// clamp.
    #[test]
    fn test_float_pixels_round_and_clamp() {
        let device = cpu_device();
        let values = vec![-0.5f32, 0.3 / 255.0, 0.7 / 255.0, 1.5, 100.6 / 255.0, 1.0];
        let pixels = Tensor::<4>::from_data(TensorData::new(values, [1, 3, 1, 2]), &device);
        let frame = ImageTensorFrames::try_new(pixels)
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        // Channels first: red [-0.5, 0.3], green [0.7, 1.5], blue [100.6, 1].
        assert_eq!(frame.get_pixel(0, 0).0, [0, 1, 101]);
        assert_eq!(frame.get_pixel(1, 0).0, [0, 255, 255]);
    }

    /// Other than 3 channels, and no frames or pixels, are `Constraint`s.
    #[test]
    fn test_try_new_checks_the_shape() {
        let device = cpu_device();
        ErrorMatcher::constraint()
            .has_cause::<ValueMismatch>()
            .assert_err(&ImageTensorFrames::try_new(Tensor::zeros(
                [2, 1, 4, 4],
                &device,
            )));
        for shape in [[0, 3, 4, 4], [2, 3, 0, 4], [2, 3, 4, 0]] {
            ErrorMatcher::constraint()
                .has_cause::<ConstraintError>()
                .assert_err(&ImageTensorFrames::try_new(Tensor::zeros(shape, &device)));
        }
    }
}
