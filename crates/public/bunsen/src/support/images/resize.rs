//! Resizing images: with `image`'s filters, or linearly without antialiasing.

use image::{
    DynamicImage,
    RgbImage,
    imageops::FilterType,
};

/// Resizes `image` to exactly `size` (`[height, width]`) with `filter`,
/// ignoring its aspect ratio.
///
/// The filters are antialiased: each widens its support by the downscale
/// ratio, as `PIL`'s do.
pub fn resize_image_exact(
    image: &DynamicImage,
    size: [usize; 2],
    filter: FilterType,
) -> DynamicImage {
    let [height, width] = size;
    image.resize_exact(width as u32, height as u32, filter)
}

/// One axis' linear taps: for each output index, the two input indices and
/// the second's weight. The output pixel's centre maps to
/// `(i + 0.5) · in / out - 0.5` in the input; below 0 it takes the first
/// pixel, past the last the last (the edges clamped).
fn linear_taps(
    input: usize,
    output: usize,
) -> Vec<(usize, usize, f32)> {
    let scale = input as f64 / output as f64;
    (0..output)
        .map(|i| {
            let pos = ((i as f64 + 0.5) * scale - 0.5).max(0.0);
            let lo = (pos.floor() as usize).min(input - 1);
            let hi = (lo + 1).min(input - 1);
            let weight = if lo == hi {
                0.0
            } else {
                (pos - lo as f64) as f32
            };
            (lo, hi, weight)
        })
        .collect()
}

/// Resizes `image` to exactly `size` (`[height, width]`) linearly, without
/// antialiasing, as RGB: each output pixel is the bilinear interpolation of
/// the four input pixels around its centre's position (half-pixel centres,
/// the edges clamped), at any scale, rounded to 8 bits. `OpenCV`'s linear
/// resize computes this in fixed point, and can differ by one level.
///
/// # Panics
/// When the image or `size` has an empty side.
pub fn resize_image_bilinear_unaliased(
    image: &DynamicImage,
    size: [usize; 2],
) -> DynamicImage {
    let rgb = image.to_rgb8();
    let (in_w, in_h) = (rgb.width() as usize, rgb.height() as usize);
    let [out_h, out_w] = size;
    assert!(
        in_w > 0 && in_h > 0 && out_h > 0 && out_w > 0,
        "resizing {in_h}x{in_w} to {out_h}x{out_w}: an empty side"
    );
    let (rows, cols) = (linear_taps(in_h, out_h), linear_taps(in_w, out_w));
    let pixel = |x: usize, y: usize, c: usize| f32::from(rgb.get_pixel(x as u32, y as u32)[c]);
    let out = RgbImage::from_fn(out_w as u32, out_h as u32, |x, y| {
        let (y0, y1, wy) = rows[y as usize];
        let (x0, x1, wx) = cols[x as usize];
        image::Rgb([0, 1, 2].map(|c| {
            let top = pixel(x0, y0, c) * (1.0 - wx) + pixel(x1, y0, c) * wx;
            let bottom = pixel(x0, y1, c) * (1.0 - wx) + pixel(x1, y1, c) * wx;
            (top * (1.0 - wy) + bottom * wy).round().clamp(0.0, 255.0) as u8
        }))
    });
    DynamicImage::ImageRgb8(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Doubling a row samples at quarter positions: `[0, 100]` becomes
    /// `[0, 25, 75, 100]`, the edges clamped.
    #[test]
    fn test_bilinear_unaliased_doubles_at_quarter_positions() {
        let image = DynamicImage::ImageRgb8(RgbImage::from_fn(2, 1, |x, _| {
            image::Rgb([(x * 100) as u8, 0, 255])
        }));
        let out = resize_image_bilinear_unaliased(&image, [1, 4]).to_rgb8();
        let row: Vec<u8> = (0..4).map(|x| out.get_pixel(x, 0)[0]).collect();
        assert_eq!(row, vec![0, 25, 75, 100]);
        assert!((0..4).all(|x| out.get_pixel(x, 0)[2] == 255));
    }

    /// Halving does not average a pixel's neighbourhood: each output samples
    /// between two inputs only, so a one-pixel spike between them is lost.
    #[test]
    fn test_bilinear_unaliased_halves_without_averaging() {
        let image = DynamicImage::ImageRgb8(RgbImage::from_fn(4, 1, |x, _| {
            image::Rgb([[0, 200, 0, 0][x as usize], 0, 0])
        }));
        let out = resize_image_bilinear_unaliased(&image, [1, 2]).to_rgb8();
        // Centres at 0.5 and 2.5: [0, 200] -> 100, [0, 0] -> 0.
        assert_eq!((out.get_pixel(0, 0)[0], out.get_pixel(1, 0)[0]), (100, 0));
    }

    /// `resize_image_exact` takes its size as `[height, width]`.
    #[test]
    fn test_resize_image_exact_takes_height_then_width() {
        let image = DynamicImage::ImageRgb8(image::RgbImage::new(10, 20));
        let out = resize_image_exact(&image, [5, 8], FilterType::Triangle);
        assert_eq!((out.height(), out.width()), (5, 8));
    }
}
