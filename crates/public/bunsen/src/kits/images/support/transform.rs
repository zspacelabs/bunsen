//! An image model's eval transform: its settings and its size arithmetic.

use burn::{
    Tensor,
    config::Config,
};

use crate::{
    contracts::unpack_shape_contract,
    errors::{
        BunsenError,
        BunsenResult,
        ConstraintError,
        Rule,
        WithOkOrPanic,
    },
    ops::images::{
        center_crop_offset,
        source_maps::SourceFrame,
        try_center_crop_or_pad,
        try_normalize,
    },
};

/// The `ImageNet` mean, per RGB channel: timm's `IMAGENET_DEFAULT_MEAN`.
pub const IMAGENET_DEFAULT_MEAN: [f32; 3] = [0.485, 0.456, 0.406];

/// The `ImageNet` standard deviation, per RGB channel: timm's
/// `IMAGENET_DEFAULT_STD`.
pub const IMAGENET_DEFAULT_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// The resampling filter an image is resized with, named as timm names it.
///
/// The filters but one are `PIL`'s: each is antialiased, its support widened
/// by the downscale ratio. [`BilinearUnaliased`](Self::BilinearUnaliased) is
/// not, and timm has no name for it.
#[derive(Config, Debug, Copy, PartialEq, Eq)]
pub enum ImageInterpolation {
    /// Nearest neighbour.
    Nearest,
    /// A triangle (linear) filter.
    Bilinear,
    /// A cubic filter (`a = -0.5`, Catmull-Rom). timm's default.
    Bicubic,
    /// A 3-lobe Lanczos filter.
    Lanczos,
    /// A box filter.
    Box,
    /// A Hamming-windowed filter.
    Hamming,
    /// A linear filter without antialiasing: each output pixel samples the
    /// input at its centre's position (half-pixel centres, the edges
    /// clamped) from the four nearest pixels, at any scale, rounded back to
    /// 8 bits. `OpenCV`'s linear resize, and torch's bilinear interpolation
    /// with `antialias=False`. timm has no such filter: its name,
    /// `bilinear_unaliased`, is bunsen's.
    BilinearUnaliased,
}

impl ImageInterpolation {
    /// The name timm's `pretrained_cfg` gives the filter: `"bicubic"`.
    pub fn timm_name(self) -> &'static str {
        match self {
            Self::Nearest => "nearest",
            Self::Bilinear => "bilinear",
            Self::Bicubic => "bicubic",
            Self::Lanczos => "lanczos",
            Self::Box => "box",
            Self::Hamming => "hamming",
            Self::BilinearUnaliased => "bilinear_unaliased",
        }
    }

    /// The filter timm's `pretrained_cfg` names, or `None` for a name it does
    /// not use.
    pub fn from_timm_name(name: &str) -> Option<Self> {
        [
            Self::Nearest,
            Self::Bilinear,
            Self::Bicubic,
            Self::Lanczos,
            Self::Box,
            Self::Hamming,
            Self::BilinearUnaliased,
        ]
        .into_iter()
        .find(|f| f.timm_name() == name)
    }
}

/// How an eval transform fits an image to the model's size, as timm's
/// `crop_mode`.
#[derive(Config, Debug, Copy, PartialEq, Eq)]
pub enum ImageCropMode {
    /// Resize, keeping the aspect ratio, so the shorter side is the scale
    /// size; then crop the centre. Part of the image is lost. timm's default.
    Center,
    /// Resize each side to the scale size, ignoring the aspect ratio; then
    /// crop the centre.
    Squash,
    /// Resize, keeping the aspect ratio, so the longer side is the scale size;
    /// then pad to the crop with the mean colour, and crop the centre. No
    /// image is lost at a `crop_pct` of 1.
    Border,
    /// Fit the image inside the size, keeping the aspect ratio (each side
    /// times `min(size_h / h, size_w / w)`, rounded half to even); then pad
    /// it, centred, with the [`pad_fill`](ImageEvalTransformConfig::pad_fill):
    /// to the size, or each side only to the next multiple of
    /// [`pad_multiple`](ImageEvalTransformConfig::pad_multiple). An odd pad
    /// puts its extra pixel after the image. No image is lost; a detector's
    /// input.
    Letterbox,
}

/// An image model's eval transform, as timm's `transforms_imagenet_eval`
/// applies it: resize to the scale size, crop (or pad) to the input size,
/// scale to `[0, 1]`, normalise.
///
/// The settings are a timm `pretrained_cfg`'s (`input_size`, `interpolation`,
/// `crop_pct`, `crop_mode`, `mean`, `std`), and the defaults
/// (`ImageEvalTransformConfig::new()`) are those timm's `resolve_data_config`
/// falls back on: a `3x224x224` input, bicubic, a `crop_pct` of 0.875,
/// center crop, the `ImageNet` mean and std.
///
/// The transform is in two halves. Decoding and resizing need the `image`
/// crate, and are the `eval` module's (feature `images`), sized by
/// [`try_resize_size`](Self::try_resize_size). The rest works on the resized
/// `[batch, channels, height, width]` pixels in `[0, 1]`:
/// [`try_crop_and_normalize`](Self::try_crop_and_normalize).
///
/// ```rust
/// use bunsen::kits::images::support::transform::ImageEvalTransformConfig;
///
/// let transform = ImageEvalTransformConfig::new();
/// // 224 / 0.875 = 256: the shorter side goes to 256, then a 224 crop.
/// assert_eq!(transform.scale_size(), [256, 256]);
/// assert_eq!(transform.resize_size([480, 640]), [256, 341]);
/// assert_eq!(transform.crop_size(), [224, 224]);
/// ```
#[derive(Config, Debug, PartialEq)]
pub struct ImageEvalTransformConfig {
    /// The channel count the model takes.
    #[config(default = 3)]
    pub channels: usize,

    /// The model's input `[height, width]`: the crop.
    #[config(default = "[224, 224]")]
    pub size: [usize; 2],

    /// The resize filter.
    #[config(default = "ImageInterpolation::Bicubic")]
    pub interpolation: ImageInterpolation,

    /// The fraction of the scale size the crop keeps: the scale size is
    /// `floor(size / crop_pct)`.
    #[config(default = 0.875)]
    pub crop_pct: f64,

    /// How the image is fitted to the scale size.
    #[config(default = "ImageCropMode::Center")]
    pub crop_mode: ImageCropMode,

    /// The normalisation mean, per channel, of `[0, 1]` pixels.
    #[config(default = "IMAGENET_DEFAULT_MEAN.to_vec()")]
    pub mean: Vec<f32>,

    /// The normalisation standard deviation, per channel.
    #[config(default = "IMAGENET_DEFAULT_STD.to_vec()")]
    pub std: Vec<f32>,

    /// [`Letterbox`](ImageCropMode::Letterbox)'s padding colour, per channel,
    /// in `[0, 1]` pixels; the [`border_fill`](Self::border_fill) when
    /// `None`.
    #[config(default = "None")]
    pub pad_fill: Option<Vec<f32>>,

    /// [`Letterbox`](ImageCropMode::Letterbox) pads each side only to the
    /// next multiple of this, not to the size: an input no larger than the
    /// fitted image needs.
    #[config(default = "None")]
    pub pad_multiple: Option<usize>,
}

/// Where an eval transform put an image in the model's input: its size
/// there, and the offset of its top-left corner. It maps a position in the
/// input back to the source image.
///
/// Returned with the input by
/// [`ImageEvalTransformConfig::try_geometry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageGeometry {
    /// The source image's `[height, width]`.
    pub source: [usize; 2],

    /// The resized image's `[height, width]`.
    pub resized: [usize; 2],

    /// Where the resized image's top-left pixel lands in the input,
    /// `[y, x]`: positive for padding, negative for a crop.
    pub offset: [i64; 2],

    /// The model input's `[height, width]`.
    pub input: [usize; 2],
}

impl ImageGeometry {
    /// Checks a batch's geometries: one per image.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Arguments
    /// - `owner`: who checks (a driver), naming the [`ConstraintError`]'s
    ///   owner.
    /// - `geometry`: each image's geometry.
    /// - `batch`: the batch's image count.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause on `geometry`, for a geometry count other
    /// than `batch`.
    pub fn try_check_batch(
        owner: &'static str,
        geometry: &[Self],
        batch: usize,
    ) -> BunsenResult<()> {
        if geometry.len() == batch {
            return Ok(());
        }
        Err(ConstraintError::new(
            owner,
            "geometry",
            Rule::Relation {
                lhs: ("geometries".into(), geometry.len().to_string()),
                op: "==",
                rhs: ("images".into(), batch.to_string()),
            },
        )
        .into())
    }

    /// The image's offset in the input, `[y, x]`, for an image its transform
    /// did not crop: a map of the whole source needs all of it.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Arguments
    /// - `what`: what needs the whole source (`"depth map"`), naming it in the
    ///   error.
    ///
    /// # Errors
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
    /// negative offset: an image its transform cropped.
    pub fn try_uncropped_offset(
        &self,
        what: &str,
    ) -> BunsenResult<[usize; 2]> {
        let [y, x] = self.offset;
        if y < 0 || x < 0 {
            return Err(BunsenError::unsupported(format!(
                "a {what} of an image its transform cropped (offset {:?})",
                self.offset
            )));
        }
        Ok([y as usize, x as usize])
    }

    /// The image's [`SourceFrame`] in an input of `input` (`[height,
    /// width]`): its content the resized image at `content_offset` (its
    /// [`try_uncropped_offset`](Self::try_uncropped_offset)), its size the
    /// source's.
    pub fn frame(
        &self,
        input: [usize; 2],
        content_offset: [usize; 2],
    ) -> SourceFrame {
        SourceFrame {
            input,
            content_offset,
            content_size: self.resized,
            size: self.source,
        }
    }

    /// Corners `x1, y1, x2, y2` in input pixels, in source pixels: less the
    /// offset, over the resized-to-source ratio on each axis, clipped to the
    /// source image.
    pub fn input_to_source_xyxy(
        &self,
        xyxy: [f32; 4],
    ) -> [f32; 4] {
        let [src_h, src_w] = self.source.map(|v| v as f64);
        let [res_h, res_w] = self.resized.map(|v| v as f64);
        let [off_y, off_x] = self.offset.map(|v| v as f64);
        let x = |v: f32| ((f64::from(v) - off_x) / (res_w / src_w)).clamp(0.0, src_w) as f32;
        let y = |v: f32| ((f64::from(v) - off_y) / (res_h / src_h)).clamp(0.0, src_h) as f32;
        [x(xyxy[0]), y(xyxy[1]), x(xyxy[2]), y(xyxy[3])]
    }
}

impl ImageEvalTransformConfig {
    /// The size the image is resized toward, `[height, width]`: each side of
    /// [`size`](Self::size) over [`crop_pct`](Self::crop_pct), floored, as
    /// timm's `math.floor(x / crop_pct)`.
    pub fn scale_size(&self) -> [usize; 2] {
        self.size
            .map(|side| (side as f64 / self.crop_pct).floor() as usize)
    }

    /// The model's input `[height, width]`, the crop: [`size`](Self::size).
    pub fn crop_size(&self) -> [usize; 2] {
        self.size
    }

    /// The `[height, width]` a `[height, width]` image is resized to, as timm
    /// and torchvision compute it.
    ///
    /// - [`Center`](ImageCropMode::Center) with a square scale size: the
    ///   shorter side to the scale size, the longer to `int(scale * long /
    ///   short)` (torchvision's `Resize(int)`).
    /// - [`Center`](ImageCropMode::Center) with a non-square scale size: both
    ///   sides over the smaller of the two ratios, rounded half to even (timm's
    ///   `ResizeKeepRatio`).
    /// - [`Squash`](ImageCropMode::Squash): the scale size.
    /// - [`Border`](ImageCropMode::Border): both sides over the larger ratio,
    ///   rounded half to even.
    /// - [`Letterbox`](ImageCropMode::Letterbox): both sides times the smaller
    ///   of `scale / side`, rounded half to even, at least 1.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x);
    /// [`resize_size`](Self::resize_size) is the panicking twin.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for an image with
    /// an empty side, or a `crop_pct` that is not in `(0, 1]`.
    pub fn try_resize_size(
        &self,
        image: [usize; 2],
    ) -> BunsenResult<[usize; 2]> {
        self.try_validate()?;
        let [height, width] = image;
        if height == 0 || width == 0 {
            return Err(ConstraintError::zero_or_empty(
                "ImageEvalTransformConfig::try_resize_size",
                "image",
            )
            .into());
        }
        let scale = self.scale_size();
        let keep_ratio = |longest: f64| {
            let ratio_h = height as f64 / scale[0] as f64;
            let ratio_w = width as f64 / scale[1] as f64;
            let ratio = ratio_h.max(ratio_w) * longest + ratio_h.min(ratio_w) * (1.0 - longest);
            [height, width].map(|side| (side as f64 / ratio).round_ties_even() as usize)
        };
        Ok(match self.crop_mode {
            ImageCropMode::Center if scale[0] == scale[1] => {
                let s = scale[0];
                let (short, long) = (height.min(width), height.max(width));
                let new_long = ((s * long) as f64 / short as f64) as usize;
                if width <= height {
                    [new_long, s]
                } else {
                    [s, new_long]
                }
            }
            ImageCropMode::Center => keep_ratio(0.0),
            ImageCropMode::Squash => scale,
            ImageCropMode::Border => keep_ratio(1.0),
            ImageCropMode::Letterbox => {
                let r = (scale[0] as f64 / height as f64).min(scale[1] as f64 / width as f64);
                [height, width].map(|side| ((side as f64 * r).round_ties_even() as usize).max(1))
            }
        })
    }

    /// The `[height, width]` a `[height, width]` image is resized to.
    ///
    /// The panicking twin of [`try_resize_size`](Self::try_resize_size).
    ///
    /// # Panics
    /// With [`try_resize_size`](Self::try_resize_size)'s error report.
    pub fn resize_size(
        &self,
        image: [usize; 2],
    ) -> [usize; 2] {
        self.try_resize_size(image).ok_or_panic()
    }

    /// The `[height, width]` the transform makes of an image resized to
    /// `resized`: the [`size`](Self::size), or in
    /// [`Letterbox`](ImageCropMode::Letterbox) mode with a
    /// [`pad_multiple`](Self::pad_multiple), each side rounded up to it.
    pub fn input_size(
        &self,
        resized: [usize; 2],
    ) -> [usize; 2] {
        match (self.crop_mode, self.pad_multiple) {
            (ImageCropMode::Letterbox, Some(m)) => resized.map(|side| side.div_ceil(m) * m),
            _ => self.size,
        }
    }

    /// Where an `image` (`[height, width]`) lands in the model's input.
    ///
    /// # Errors
    /// As [`try_resize_size`](Self::try_resize_size).
    pub fn try_geometry(
        &self,
        image: [usize; 2],
    ) -> BunsenResult<ImageGeometry> {
        let resized = self.try_resize_size(image)?;
        let input = self.input_size(resized);
        let offset = [0, 1].map(|axis| {
            let (side, out) = (resized[axis], input[axis]);
            if side <= out {
                ((out - side) / 2) as i64
            } else {
                -(center_crop_offset(side, out) as i64)
            }
        });
        Ok(ImageGeometry {
            source: image,
            resized,
            offset,
            input,
        })
    }

    /// The padding colour of [`Border`](ImageCropMode::Border) mode, per
    /// channel, in `[0, 1]` pixels: timm's `round(255 * mean)`, as an 8-bit
    /// value scaled back.
    pub fn border_fill(&self) -> Vec<f32> {
        self.mean
            .iter()
            .map(|m| (255.0 * *m as f64).round_ties_even() as f32 / 255.0)
            .collect()
    }

    /// The second half of the transform: crops the resized images to their
    /// [`input_size`](Self::input_size) at torchvision's offsets (padding
    /// with 0 where a side is short, with the
    /// [`border_fill`](Self::border_fill) in [`Border`](ImageCropMode::Border)
    /// mode, with the [`pad_fill`](Self::pad_fill) in
    /// [`Letterbox`](ImageCropMode::Letterbox) mode), then normalises them.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x);
    /// [`crop_and_normalize`](Self::crop_and_normalize) is the panicking twin.
    ///
    /// # Arguments
    /// - `resized`: a `[batch, channels, height, width]` batch of `[0, 1]`
    ///   pixels, each image resized to [`resize_size`](Self::resize_size) of
    ///   its own.
    ///
    /// # Returns
    /// The `[batch, channels, input_h, input_w]` model input.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) when the images'
    /// channels are not [`channels`](Self::channels), or the mean or std do
    /// not hold one value per channel.
    pub fn try_crop_and_normalize(
        &self,
        resized: Tensor<4>,
    ) -> BunsenResult<Tensor<4>> {
        self.try_validate()?;
        let [_batch, channels, _height, _width] = unpack_shape_contract!(
            ["batch", "channels", "height", "width"],
            &resized,
            &["batch", "channels", "height", "width"],
        );
        if channels != self.channels {
            return Err(ConstraintError::new(
                "ImageEvalTransformConfig::try_crop_and_normalize",
                "resized",
                Rule::Relation {
                    lhs: ("the images' channels".into(), channels.to_string()),
                    op: "==",
                    rhs: ("channels".into(), self.channels.to_string()),
                },
            )
            .into());
        }
        let fill = match self.crop_mode {
            ImageCropMode::Border => self.border_fill(),
            ImageCropMode::Letterbox => self.pad_fill.clone().unwrap_or_else(|| self.border_fill()),
            ImageCropMode::Center | ImageCropMode::Squash => vec![0.0; channels],
        };
        let [_, _, height, width] = resized.dims();
        let size = self.input_size([height, width]);
        let cropped = try_center_crop_or_pad(resized, size, &fill)?;
        try_normalize(cropped, &self.mean, &self.std)
    }

    /// The second half of the transform: crop, then normalise.
    ///
    /// The panicking twin of
    /// [`try_crop_and_normalize`](Self::try_crop_and_normalize).
    ///
    /// # Panics
    /// With [`try_crop_and_normalize`](Self::try_crop_and_normalize)'s error
    /// report.
    pub fn crop_and_normalize(
        &self,
        resized: Tensor<4>,
    ) -> Tensor<4> {
        self.try_crop_and_normalize(resized).ok_or_panic()
    }

    /// Checks the settings that every use reads.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a `crop_pct`
    /// not in `(0, 1]`, an empty size, or a mean or std that does not hold
    /// one value per channel.
    pub fn try_validate(&self) -> BunsenResult<()> {
        if !(self.crop_pct > 0.0 && self.crop_pct <= 1.0) {
            return Err(ConstraintError::out_of_range(
                "ImageEvalTransformConfig",
                "crop_pct",
                self.crop_pct,
                "(0, 1]",
            )
            .into());
        }
        if self.size.contains(&0) {
            return Err(ConstraintError::zero_or_empty("ImageEvalTransformConfig", "size").into());
        }
        if self.pad_multiple == Some(0) {
            return Err(
                ConstraintError::zero_or_empty("ImageEvalTransformConfig", "pad_multiple").into(),
            );
        }
        if let Some(fill) = &self.pad_fill
            && fill.len() != self.channels
        {
            return Err(ConstraintError::new(
                "ImageEvalTransformConfig",
                "pad_fill",
                Rule::Relation {
                    lhs: ("pad_fill.len()".into(), fill.len().to_string()),
                    op: "==",
                    rhs: ("channels".into(), self.channels.to_string()),
                },
            )
            .into());
        }
        for (field, len) in [("mean", self.mean.len()), ("std", self.std.len())] {
            if len != self.channels {
                return Err(ConstraintError::new(
                    "ImageEvalTransformConfig",
                    field,
                    Rule::Relation {
                        lhs: (format!("{field}.len()"), len.to_string()),
                        op: "==",
                        rhs: ("channels".into(), self.channels.to_string()),
                    },
                )
                .into());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        support::testing::cpu_device,
    };

    /// The defaults are `resolve_data_config`'s fallbacks.
    #[test]
    fn test_defaults_are_timms() {
        let t = ImageEvalTransformConfig::new();
        assert_eq!(t.channels, 3);
        assert_eq!(t.size, [224, 224]);
        assert_eq!(t.interpolation, ImageInterpolation::Bicubic);
        assert_eq!(t.crop_pct, 0.875);
        assert_eq!(t.crop_mode, ImageCropMode::Center);
        assert_eq!(t.mean, IMAGENET_DEFAULT_MEAN.to_vec());
        assert_eq!(t.std, IMAGENET_DEFAULT_STD.to_vec());
    }

    /// The scale size floors: `math.floor(x / crop_pct)`.
    #[test]
    fn test_scale_size_floors() {
        for (size, crop_pct, want) in [
            (224, 0.875, 256),
            (224, 0.95, 235),
            (224, 0.9, 248),
            (288, 1.0, 288),
            (160, 0.95, 168),
            (384, 1.0, 384),
        ] {
            let t = ImageEvalTransformConfig::new()
                .with_size([size, size])
                .with_crop_pct(crop_pct);
            assert_eq!(t.scale_size(), [want, want], "{size} at {crop_pct}");
        }
    }

    /// torchvision's `Resize(int)`: the shorter side to the scale, the
    /// longer to `int(s * long / short)`, either orientation.
    #[test]
    fn test_center_square_resizes_the_shorter_side() {
        let t = ImageEvalTransformConfig::new();
        // 256 * 640 / 480 = 341.33.. -> 341.
        assert_eq!(t.resize_size([480, 640]), [256, 341]);
        assert_eq!(t.resize_size([640, 480]), [341, 256]);
        assert_eq!(t.resize_size([300, 300]), [256, 256]);
        // 256 * 1001 / 500 = 512.512 -> 512.
        assert_eq!(t.resize_size([500, 1001]), [256, 512]);
    }

    /// A non-square scale size takes timm's `ResizeKeepRatio(longest=0)`:
    /// both sides over the smaller ratio, rounded half to even.
    #[test]
    fn test_center_non_square_keeps_the_ratio() {
        let t = ImageEvalTransformConfig::new()
            .with_size([200, 100])
            .with_crop_pct(1.0);
        // ratios 400/200 = 2, 400/100 = 4: over 2 -> [200, 200].
        assert_eq!(t.resize_size([400, 400]), [200, 200]);
        // ratios 3/200, 5/100: min 0.015 -> 3/0.015 = 200, 5/0.015 = 333.3.
        assert_eq!(t.resize_size([3, 5]), [200, 333]);
    }

    /// Squash resizes both sides to the scale size, whatever the aspect.
    #[test]
    fn test_squash_ignores_the_ratio() {
        let t = ImageEvalTransformConfig::new().with_crop_mode(ImageCropMode::Squash);
        assert_eq!(t.resize_size([480, 640]), [256, 256]);
    }

    /// Border fits the longer side: both sides over the larger ratio.
    #[test]
    fn test_border_fits_the_longer_side() {
        let t = ImageEvalTransformConfig::new()
            .with_crop_mode(ImageCropMode::Border)
            .with_crop_pct(1.0);
        // ratios 480/224, 640/224: max 2.857.. -> 168, 224.
        assert_eq!(t.resize_size([480, 640]), [168, 224]);
    }

    /// The border fill is the mean as an 8-bit colour.
    #[test]
    fn test_border_fill_rounds_the_mean_to_8_bits() {
        let t = ImageEvalTransformConfig::new();
        // round(255 * [0.485, 0.456, 0.406]) = [124, 116, 104].
        assert_eq!(
            t.border_fill(),
            vec![124.0 / 255.0, 116.0 / 255.0, 104.0 / 255.0]
        );
    }

    /// Crop then normalise, at the right window.
    #[test]
    fn test_crop_and_normalize() {
        let device = cpu_device();
        let t = ImageEvalTransformConfig::new()
            .with_channels(1)
            .with_size([2, 2])
            .with_mean(vec![0.5])
            .with_std(vec![0.25]);
        let resized = Tensor::<4>::from_floats(
            [[[
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.75, 0.0],
                [0.0, 0.5, 0.25, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ]]],
            &device,
        );
        let out = t.crop_and_normalize(resized);
        let want = Tensor::<4>::from_floats([[[[2.0, 1.0], [0.0, -1.0]]]], &device);
        out.to_data().assert_eq(&want.to_data(), true);
    }

    /// Images whose channels are not the transform's are `Constraint`.
    #[test]
    fn test_try_crop_and_normalize_rejects_the_wrong_channels() {
        let device = cpu_device();
        let t = ImageEvalTransformConfig::new();
        ErrorMatcher::constraint()
            .message_contains("the images' channels (1) must be == channels (3)")
            .assert_err(&t.try_crop_and_normalize(Tensor::<4>::zeros([1, 1, 256, 256], &device)));
    }

    /// A `crop_pct` outside `(0, 1]`, or `NaN`, is `Constraint`.
    #[test]
    fn test_try_validate_rejects_a_bad_crop_pct() {
        for crop_pct in [0.0, -0.5, 1.5, f64::NAN] {
            ErrorMatcher::constraint()
                .message_contains("crop_pct")
                .assert_err(
                    &ImageEvalTransformConfig::new()
                        .with_crop_pct(crop_pct)
                        .try_validate(),
                );
        }
    }

    /// A detector's letterbox at 640: no antialiasing, grey 114, `[0, 1]`
    /// pixels, each side padded to a multiple of 32.
    fn letterbox() -> ImageEvalTransformConfig {
        ImageEvalTransformConfig::new()
            .with_size([640, 640])
            .with_crop_pct(1.0)
            .with_crop_mode(ImageCropMode::Letterbox)
            .with_interpolation(ImageInterpolation::BilinearUnaliased)
            .with_mean(vec![0.0; 3])
            .with_std(vec![1.0; 3])
            .with_pad_fill(Some(vec![114.0 / 255.0; 3]))
            .with_pad_multiple(Some(32))
    }

    /// Letterbox multiplies each side by the fit ratio and rounds half to
    /// even (`342 · 1.25 = 427.5` is 428), upscaling as it downscales.
    #[test]
    fn test_letterbox_fits_by_multiplying() {
        let t = letterbox();
        assert_eq!(t.resize_size([342, 512]), [428, 640]);
        assert_eq!(t.resize_size([340, 512]), [425, 640]);
        assert_eq!(t.resize_size([512, 341]), [640, 426]);
        assert_eq!(t.resize_size([1280, 1280]), [640, 640]);
    }

    /// Each side pads to the next multiple of 32, or to the size without a
    /// multiple; an odd pad puts its extra pixel after the image.
    #[test]
    fn test_letterbox_geometry() {
        let t = letterbox();
        let g = t.try_geometry([340, 512]).unwrap();
        assert_eq!(g.resized, [425, 640]);
        assert_eq!(g.input, [448, 640]);
        assert_eq!(g.offset, [11, 0]);
        let square = t
            .clone()
            .with_pad_multiple(None)
            .try_geometry([340, 512])
            .unwrap();
        assert_eq!((square.input, square.offset), ([640, 640], [107, 0]));
        // A crop's offset is negative.
        let center = ImageEvalTransformConfig::new()
            .try_geometry([256, 256])
            .unwrap();
        assert_eq!((center.resized, center.offset), ([256, 256], [-16, -16]));
    }

    /// Boxes go back less the pad, over each axis' own resized-to-source
    /// ratio, clipped to the source.
    #[test]
    fn test_input_to_source_xyxy() {
        let g = letterbox().try_geometry([342, 512]).unwrap();
        // 428 / 342 down, 640 / 512 across; the pad is 10 above.
        let [x1, y1, x2, y2] = g.input_to_source_xyxy([10.0, 20.0, 650.0, 438.0]);
        assert_eq!(x1, 8.0);
        assert!((y1 - 10.0 * 342.0 / 428.0).abs() < 1e-4, "{y1}");
        assert_eq!((x2, y2), (512.0, 342.0));
    }

    /// The letterbox pads with its fill to its input size.
    #[test]
    fn test_letterbox_pads_with_its_fill() {
        let device = cpu_device();
        let t = letterbox()
            .with_channels(1)
            .with_mean(vec![0.0])
            .with_std(vec![1.0]);
        let t = t.with_pad_fill(Some(vec![0.5])).with_pad_multiple(Some(4));
        let out = t.crop_and_normalize(Tensor::<4>::ones([1, 1, 2, 3], &device));
        let want = Tensor::<4>::from_floats(
            [[[
                [0.5, 0.5, 0.5, 0.5],
                [1.0, 1.0, 1.0, 0.5],
                [1.0, 1.0, 1.0, 0.5],
                [0.5, 0.5, 0.5, 0.5],
            ]]],
            &device,
        );
        out.to_data().assert_eq(&want.to_data(), true);
    }

    /// A pad multiple of 0, or a fill of the wrong length, is `Constraint`.
    #[test]
    fn test_letterbox_refusals() {
        ErrorMatcher::constraint()
            .message_contains("pad_multiple")
            .assert_err(&letterbox().with_pad_multiple(Some(0)).try_validate());
        ErrorMatcher::constraint()
            .message_contains("pad_fill")
            .assert_err(&letterbox().with_pad_fill(Some(vec![0.5])).try_validate());
    }

    /// Every interpolation's timm name reads back as itself; a name no
    /// interpolation has reads as `None`.
    #[test]
    fn test_interpolation_timm_names_round_trip() {
        for f in [
            ImageInterpolation::Nearest,
            ImageInterpolation::Bilinear,
            ImageInterpolation::Bicubic,
            ImageInterpolation::Lanczos,
            ImageInterpolation::Box,
            ImageInterpolation::Hamming,
            ImageInterpolation::BilinearUnaliased,
        ] {
            assert_eq!(ImageInterpolation::from_timm_name(f.timm_name()), Some(f));
        }
        assert_eq!(ImageInterpolation::from_timm_name("random"), None);
    }

    /// A letterboxed image's frame is its resized span at its offset; a
    /// cropped image has no uncropped offset; a batch needs one geometry per
    /// image.
    #[test]
    fn test_geometry_frames() {
        let letterboxed = ImageGeometry {
            source: [20, 30],
            resized: [21, 32],
            offset: [5, 0],
            input: [32, 32],
        };
        let offset = letterboxed.try_uncropped_offset("class map").unwrap();
        assert_eq!(offset, [5, 0]);
        assert_eq!(
            letterboxed.frame([32, 32], offset),
            SourceFrame {
                input: [32, 32],
                content_offset: [5, 0],
                content_size: [21, 32],
                size: [20, 30],
            }
        );
        let cropped = ImageGeometry {
            offset: [-2, 0],
            ..letterboxed
        };
        ErrorMatcher::unsupported()
            .message_contains("a depth map of an image its transform cropped")
            .assert_err(&cropped.try_uncropped_offset("depth map"));

        let geometry = [letterboxed, cropped];
        assert!(ImageGeometry::try_check_batch("test", &geometry, 2).is_ok());
        ErrorMatcher::constraint()
            .constraint_on("test", "geometry")
            .message_contains("geometries (1) must be == images (2)")
            .assert_err(&ImageGeometry::try_check_batch("test", &geometry[..1], 2));
    }
}
