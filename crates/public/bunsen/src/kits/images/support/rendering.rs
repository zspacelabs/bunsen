//! # A source map's pixels as an image
//!
//! What a [`SourceMap`] looks like, at the map's size, for a person to see or
//! a file to hold, as the `image` crate's buffers (feature `images`):
//!
//! - a float map (a [`DepthMap`](crate::kits::images::depth::driver::DepthMap))
//!   over a range `[low, high]` of its values: 16-bit levels, `low` 0
//!   ([`SourceMap::to_luma16_over`]), or the colour ramp [`RAMP`], `low` its
//!   start ([`SourceMap::to_ramp_rgb`], each colour [`ramp_color`]);
//! - an index map (a
//!   [`ClassMap`](crate::kits::images::segmentation::driver::ClassMap)'s
//!   `indices`): its indices as levels, 8-bit or 16-bit by the class count
//!   ([`SourceMap::to_index_image`]), or each index its [`palette_color`]
//!   ([`SourceMap::to_palette_rgb`]);
//! - a set of pixels (an instance mask over its frame,
//!   [`InstanceMask::to_dense`](crate::kits::images::detection::driver::InstanceMask::to_dense)):
//!   0 or 255 ([`SourceMap::to_luma8`]); and a 16-bit map (an image's instance
//!   masks painted as labels,
//!   [`InstanceMask::label_map`](crate::kits::images::detection::driver::InstanceMask::label_map))
//!   as its levels ([`SourceMap::to_luma16`]);
//! - [`overlay`]: any colour rendering blended half over its source image.

use alloc::vec::Vec;

use image::{
    DynamicImage,
    GrayImage,
    ImageBuffer,
    Luma,
    Pixel,
    RgbImage,
};

use crate::kits::images::support::source_map::SourceMap;

/// Index `index`'s palette colour: hues a golden angle apart, so neighbouring
/// indices differ, at a fixed saturation (0.65) and value (0.95).
///
/// ```rust
/// use bunsen::kits::images::support::rendering::palette_color;
///
/// assert_eq!(palette_color(0), [242, 85, 85]);
/// assert_ne!(palette_color(1), palette_color(2));
/// ```
pub fn palette_color(index: usize) -> [u8; 3] {
    let hue = (index as f64 * 137.507_764_050_037_85) % 360.0;
    let (s, v) = (0.65, 0.95);
    let c = v * s;
    let x = c * (1.0 - ((hue / 60.0) % 2.0 - 1.0).abs());
    let (r, g, b) = match (hue / 60.0) as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = v - c;
    [r, g, b].map(|channel| ((channel + m) * 255.0).round() as u8)
}

/// The colour ramp's stops, from its start (0) to its end (1): a dark blue, a
/// purple, a red, an orange-yellow, a pale yellow.
pub const RAMP: [[f32; 3]; 5] = [
    [20.0, 24.0, 82.0],
    [120.0, 40.0, 140.0],
    [225.0, 75.0, 70.0],
    [250.0, 180.0, 60.0],
    [252.0, 250.0, 200.0],
];

/// [`RAMP`]'s colour at `t`, clamped to `[0, 1]`: linear between its stops.
///
/// ```rust
/// use bunsen::kits::images::support::rendering::ramp_color;
///
/// assert_eq!(ramp_color(0.0), [20, 24, 82]);
/// assert_eq!(ramp_color(2.0), [252, 250, 200]);
/// ```
pub fn ramp_color(t: f32) -> [u8; 3] {
    let x = t.clamp(0.0, 1.0) * (RAMP.len() - 1) as f32;
    let i = (x.floor() as usize).min(RAMP.len() - 2);
    let f = x - i as f32;
    core::array::from_fn(|c| (RAMP[i][c] * (1.0 - f) + RAMP[i + 1][c] * f).round() as u8)
}

/// The image of `size` (`[height, width]`) holding `subpixels`, row-major.
fn image_of<P: Pixel>(
    size: [usize; 2],
    subpixels: Vec<P::Subpixel>,
) -> ImageBuffer<P, Vec<P::Subpixel>> {
    let [height, width] = size;
    ImageBuffer::from_raw(width as u32, height as u32, subpixels).expect("a map's pixels")
}

impl SourceMap<f32> {
    /// The map over `[low, high]` as 16-bit levels: `low` 0, `high` 65535,
    /// linear between, saturating outside; all 0 where `high <= low`.
    ///
    /// Over the map's own [`range`](SourceMap::range), the whole range of
    /// levels: a depth map's, near dark.
    pub fn to_luma16_over(
        &self,
        [low, high]: [f32; 2],
    ) -> ImageBuffer<Luma<u16>, Vec<u16>> {
        let span = high - low;
        let levels = self
            .values()
            .iter()
            .map(|&v| {
                if span > 0.0 {
                    ((v - low) / span * 65535.0).round() as u16
                } else {
                    0
                }
            })
            .collect();
        image_of(self.size(), levels)
    }

    /// The map over `[low, high]` through [`RAMP`]: each value's
    /// [`ramp_color`] at `(v - low) / (high - low)`; the ramp's end where
    /// `high <= low`.
    ///
    /// A depth map's preview, near bright, is its inverse depths over their
    /// range:
    ///
    /// ```rust
    /// use bunsen::kits::images::{
    ///     depth::driver::DepthMap,
    ///     support::rendering::ramp_color,
    /// };
    ///
    /// let depth = DepthMap::new([1, 2], vec![1.0, 4.0]);
    /// let [near, far] = depth.range().unwrap();
    /// let preview = depth
    ///     .map_values(|d| d.recip())
    ///     .to_ramp_rgb([far.recip(), near.recip()]);
    /// assert_eq!(preview.get_pixel(0, 0).0, ramp_color(1.0));
    /// assert_eq!(preview.get_pixel(1, 0).0, ramp_color(0.0));
    /// ```
    pub fn to_ramp_rgb(
        &self,
        [low, high]: [f32; 2],
    ) -> RgbImage {
        let span = high - low;
        let pixels = self
            .values()
            .iter()
            .flat_map(|&v| ramp_color(if span > 0.0 { (v - low) / span } else { 1.0 }))
            .collect();
        image_of(self.size(), pixels)
    }
}

impl SourceMap<u32> {
    /// The map's indices as levels: 8-bit for at most 256 `classes`, else
    /// 16-bit.
    ///
    /// `classes` is the count the indices are below, as a
    /// [`ClassMap`](crate::kits::images::segmentation::driver::ClassMap)'s
    /// are; an index past the depth's levels keeps its low bits.
    pub fn to_index_image(
        &self,
        classes: usize,
    ) -> DynamicImage {
        if classes <= 256 {
            let levels = self.values().iter().map(|&i| i as u8).collect();
            DynamicImage::ImageLuma8(image_of(self.size(), levels))
        } else {
            let levels = self.values().iter().map(|&i| i as u16).collect();
            DynamicImage::ImageLuma16(image_of(self.size(), levels))
        }
    }

    /// Each pixel its index's [`palette_color`].
    pub fn to_palette_rgb(&self) -> RgbImage {
        let pixels = self
            .values()
            .iter()
            .flat_map(|&i| palette_color(i as usize))
            .collect();
        image_of(self.size(), pixels)
    }
}

impl SourceMap<u16> {
    /// The map's values as 16-bit levels.
    pub fn to_luma16(&self) -> ImageBuffer<Luma<u16>, Vec<u16>> {
        image_of(self.size(), self.values().to_vec())
    }
}

impl SourceMap<bool> {
    /// The set pixels 255, the rest 0.
    pub fn to_luma8(&self) -> GrayImage {
        let levels = self
            .values()
            .iter()
            .map(|&set| if set { 255 } else { 0 })
            .collect();
        image_of(self.size(), levels)
    }
}

/// `rendering` blended half over `image`: each channel the mean of the two,
/// rounded up.
///
/// # Panics
/// For an `image` of another size than the rendering's.
pub fn overlay(
    mut rendering: RgbImage,
    image: &RgbImage,
) -> RgbImage {
    assert_eq!(
        rendering.dimensions(),
        image.dimensions(),
        "a rendering over an image of its size"
    );
    for (o, p) in rendering.pixels_mut().zip(image.pixels()) {
        for c in 0..3 {
            o.0[c] = (u16::from(o.0[c]) + u16::from(p.0[c])).div_ceil(2) as u8;
        }
    }
    rendering
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 2x3 float map, 1 to 4.
    fn depths() -> SourceMap<f32> {
        SourceMap::new([2, 3], vec![1.0, 2.0, 4.0, 2.0, 1.0, 3.0])
    }

    /// A 2x3 index map of classes 0 and 2.
    fn indices() -> SourceMap<u32> {
        SourceMap::new([2, 3], vec![2, 2, 0, 2, 0, 2])
    }

    /// The palette's first colours are distinct; its first four.
    #[test]
    fn test_palette_color() {
        let mut colors: Vec<[u8; 3]> = (0..19).map(palette_color).collect();
        colors.sort_unstable();
        colors.dedup();
        assert_eq!(colors.len(), 19);
        assert_eq!(
            [0, 1, 2, 3].map(palette_color),
            [
                [242, 85, 85],
                [85, 242, 131],
                [177, 85, 242],
                [242, 223, 85]
            ]
        );
    }

    /// The ramp is its stops at their places, linear between, clamped
    /// outside `[0, 1]`.
    #[test]
    fn test_ramp_color() {
        assert_eq!(ramp_color(0.0), [20, 24, 82]);
        assert_eq!(ramp_color(0.125), [70, 32, 111]);
        assert_eq!(ramp_color(0.5), [225, 75, 70]);
        assert_eq!(ramp_color(1.0), [252, 250, 200]);
        assert_eq!(ramp_color(-1.0), ramp_color(0.0));
        assert_eq!(ramp_color(2.0), ramp_color(1.0));
    }

    /// The 16-bit levels span the bounds, saturate outside them, and are 0
    /// over a flat range.
    #[test]
    fn test_to_luma16_over() {
        let map = depths();
        let range = map.range().unwrap();
        let levels = map.to_luma16_over(range);
        assert_eq!(levels.dimensions(), (3, 2));
        assert_eq!(levels.into_raw(), [0, 21845, 65535, 21845, 0, 43690]);
        assert_eq!(
            map.to_luma16_over([2.0, 3.0]).into_raw(),
            [0, 0, 65535, 0, 0, 65535]
        );
        assert_eq!(map.to_luma16_over([2.0, 2.0]).into_raw(), [0; 6]);
    }

    /// A depth map's preview (its inverse depths over their range) is the
    /// ramp's end at the least depth and its start at the greatest; a flat
    /// range is the ramp's end.
    #[test]
    fn test_to_ramp_rgb() {
        let map = depths();
        let preview = map
            .map_values(|d| d.recip())
            .to_ramp_rgb([0.25, 1.0])
            .into_raw();
        let expected: Vec<u8> = [
            [252, 250, 200],
            [155, 52, 117],
            [20, 24, 82],
            [155, 52, 117],
            [252, 250, 200],
            [64, 31, 108],
        ]
        .concat();
        assert_eq!(preview, expected);
        let direct = map.to_ramp_rgb(map.range().unwrap());
        assert_eq!(direct.get_pixel(2, 1).0, [242, 145, 63]);
        assert_eq!(
            map.to_ramp_rgb([1.0, 1.0]).get_pixel(0, 0).0,
            ramp_color(1.0)
        );
    }

    /// The index image is 8-bit to 256 classes, then 16-bit; the colour map
    /// is the palette.
    #[test]
    fn test_index_and_palette_images() {
        let map = indices();
        let DynamicImage::ImageLuma8(narrow) = map.to_index_image(256) else {
            panic!("an 8-bit image for 256 classes");
        };
        assert_eq!(narrow.into_raw(), [2, 2, 0, 2, 0, 2]);
        let DynamicImage::ImageLuma16(wide) = map.to_index_image(257) else {
            panic!("a 16-bit image for 257 classes");
        };
        assert_eq!(wide.into_raw(), [2, 2, 0, 2, 0, 2]);

        let colors = map.to_palette_rgb();
        assert_eq!(colors.dimensions(), (3, 2));
        assert_eq!(colors.get_pixel(0, 0).0, [177, 85, 242]);
        assert_eq!(colors.get_pixel(2, 0).0, [242, 85, 85]);
    }

    /// A set of pixels is 255 where set; a 16-bit map is its values.
    #[test]
    fn test_luma8_and_luma16() {
        let set = SourceMap::new([1, 3], vec![true, false, true]);
        assert_eq!(set.to_luma8().into_raw(), [255, 0, 255]);
        let labels = SourceMap::new([3, 1], vec![0u16, 1, 65535]);
        let image = labels.to_luma16();
        assert_eq!(image.dimensions(), (1, 3));
        assert_eq!(image.into_raw(), [0, 1, 65535]);
    }

    /// The overlay is each channel's mean, rounded up.
    #[test]
    fn test_overlay() {
        let colors = indices().to_palette_rgb();
        let black = RgbImage::new(3, 2);
        let blended = overlay(colors.clone(), &black);
        assert_eq!(blended.get_pixel(2, 0).0, [121, 43, 43]);
        assert_eq!(blended.get_pixel(0, 0).0, [89, 43, 121]);
        let tinted = RgbImage::from_pixel(3, 2, [10, 20, 31].into());
        assert_eq!(overlay(colors, &tinted).get_pixel(2, 0).0, [126, 53, 58]);
    }

    /// An image of another size is refused.
    #[test]
    #[should_panic(expected = "a rendering over an image of its size")]
    fn test_overlay_refuses_another_size() {
        overlay(indices().to_palette_rgb(), &RgbImage::new(2, 3));
    }
}
