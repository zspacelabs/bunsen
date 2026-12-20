//! Resizing images: with `image`'s filters, or unaliased linear or cubic.

use image::{
    DynamicImage,
    Rgb32FImage,
    RgbImage,
    imageops::FilterType,
};

use crate::support::math::{
    bicubic_taps,
    bilinear_taps,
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
    let (rows, cols) = (
        bilinear_taps(in_h, out_h, false),
        bilinear_taps(in_w, out_w, false),
    );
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

/// Resizes `image` to exactly `size` (`[height, width]`) cubically, without
/// antialiasing, as float RGB: its pixels in `[0, 1]` (8-bit values over
/// 255), each output pixel the [`bicubic_taps`] of the four by four input
/// pixels around its centre's position (half-pixel centres, the edges
/// replicated), at any scale, neither rounded nor clamped: the cubic
/// overshoots past `[0, 1]` at sharp edges.
///
/// `OpenCV`'s `resize` with `INTER_CUBIC` (Keys' kernel at `a = -0.75`) of
/// float pixels, as Depth Anything's and Video-Depth-Anything's
/// preprocessing calls it on `image / 255`; torch's
/// `interpolate(mode="bicubic", align_corners=False)` computes the same.
/// Rows are resized first, then columns, in `f64`, and the result rounded
/// to `f32` once.
///
/// # Panics
/// When the image or `size` has an empty side.
pub fn resize_image_bicubic_unaliased(
    image: &DynamicImage,
    size: [usize; 2],
) -> DynamicImage {
    let rgb = image.to_rgb32f();
    let (in_w, in_h) = (rgb.width() as usize, rgb.height() as usize);
    let [out_h, out_w] = size;
    assert!(
        in_w > 0 && in_h > 0 && out_h > 0 && out_w > 0,
        "resizing {in_h}x{in_w} to {out_h}x{out_w}: an empty side"
    );
    let rows = bicubic_taps(in_h, out_h, in_h as f64 / out_h as f64);
    let cols = bicubic_taps(in_w, out_w, in_w as f64 / out_w as f64);
    let pixels = rgb.as_raw();
    // Each input row resized across, `[in_h, out_w, 3]`.
    let mut across = vec![0.0f64; in_h * out_w * 3];
    for y in 0..in_h {
        for (x, (indices, weights)) in cols.iter().enumerate() {
            for c in 0..3 {
                across[(y * out_w + x) * 3 + c] = indices
                    .iter()
                    .zip(weights)
                    .map(|(&i, w)| f64::from(pixels[(y * in_w + i) * 3 + c]) * w)
                    .sum();
            }
        }
    }
    let mut out = Vec::with_capacity(out_h * out_w * 3);
    for (indices, weights) in &rows {
        for x in 0..out_w {
            for c in 0..3 {
                let v: f64 = indices
                    .iter()
                    .zip(weights)
                    .map(|(&j, w)| across[(j * out_w + x) * 3 + c] * w)
                    .sum();
                out.push(v as f32);
            }
        }
    }
    let out = Rgb32FImage::from_raw(out_w as u32, out_h as u32, out).expect("the resized pixels");
    DynamicImage::ImageRgb32F(out)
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

    /// A constant image stays constant through the cubic (its weights sum
    /// to 1), as `[0, 1]` floats; a sharp edge overshoots past `[0, 1]`,
    /// unclamped.
    #[test]
    fn test_bicubic_unaliased_keeps_constants_and_overshoots() {
        let grey = DynamicImage::ImageRgb8(RgbImage::from_pixel(5, 3, image::Rgb([51, 102, 255])));
        let out = resize_image_bicubic_unaliased(&grey, [7, 4]).to_rgb32f();
        assert_eq!((out.height(), out.width()), (7, 4));
        for p in out.pixels() {
            for (v, want) in p.0.iter().zip([0.2f32, 0.4, 1.0]) {
                assert!((v - want).abs() < 1e-6, "{v} vs {want}");
            }
        }
        let edge = DynamicImage::ImageRgb8(RgbImage::from_fn(4, 1, |x, _| {
            let v = if x < 2 { 0 } else { 255 };
            image::Rgb([v, v, v])
        }));
        let out = resize_image_bicubic_unaliased(&edge, [1, 8]).to_rgb32f();
        let row: Vec<f32> = (0..8).map(|x| out.get_pixel(x, 0)[0]).collect();
        assert!(
            row.iter().any(|&v| v < 0.0) && row.iter().any(|&v| v > 1.0),
            "{row:?}"
        );
    }

    /// `resize_image_exact` takes its size as `[height, width]`.
    #[test]
    fn test_resize_image_exact_takes_height_then_width() {
        let image = DynamicImage::ImageRgb8(image::RgbImage::new(10, 20));
        let out = resize_image_exact(&image, [5, 8], FilterType::Triangle);
        assert_eq!((out.height(), out.width()), (5, 8));
    }
}
