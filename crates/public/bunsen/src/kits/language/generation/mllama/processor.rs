//! Mllama's inputs: its image processor's tiles, and its processor's
//! cross-attention mask.
//!
//! An image is placed on a canvas of whole tiles: the arrangement
//! ([`MllamaImageProcessorConfig::tile_arrangements`]) that scales it least,
//! upscaling if any can, else downscaling least
//! ([`MllamaImageProcessorConfig::canvas`]); resized to fit the canvas with
//! its aspect kept ([`MllamaImageProcessorConfig::fit_to_canvas`]), padded at
//! the bottom and right, and cut into tiles row by row. A text token attends to
//! the tiles of the image whose token it follows
//! ([`mllama_cross_attention_spans`]).
//!
//! The geometry and the mask are `transformers`' `MllamaImageProcessor` and
//! `MllamaProcessor`, as they compute them; the pixels
//! (`MllamaImageProcessorConfig::process`, feature `images`) are its PIL
//! processor's, up to the resampling's rounding.

use alloc::{
    vec,
    vec::Vec,
};
use core::ops::Range;

use burn::{
    Tensor,
    config::Config,
    prelude::Int,
    tensor::{
        Device,
        TensorData,
    },
};

/// The text tokens each image of a prompt is attended from: for each image
/// token, from it to the next image token, or to the end; a run of image
/// tokens shares the span after the run's last. `transformers`'
/// `get_cross_attention_token_mask`, its spans as ranges.
pub fn mllama_cross_attention_spans<T: PartialEq + Copy>(
    ids: &[T],
    image_token: T,
) -> Vec<Range<usize>> {
    let locations: Vec<usize> = ids
        .iter()
        .enumerate()
        .filter(|(_, id)| **id == image_token)
        .map(|(i, _)| i)
        .collect();
    let mut spans: Vec<Range<usize>> = locations
        .iter()
        .zip(locations.iter().skip(1).chain([&ids.len()]))
        .map(|(&start, &end)| start..end)
        .collect();
    // A run of image tokens attends from each to the run's end span.
    let mut last_end = ids.len();
    for span in spans.iter_mut().rev() {
        if span.start + 1 == span.end {
            span.end = last_end;
        }
        last_end = span.end;
    }
    spans
}

/// The processor's cross-attention mask over prompts: `[B, T, I,
/// max_tiles]`, `T` the longest prompt and `I` the most images, 1 where a
/// text token attends to a tile: each image's tiles (`num_tiles` per image),
/// over its [`mllama_cross_attention_spans`]. `transformers`'
/// `convert_sparse_cross_attention_mask_to_dense`.
pub fn mllama_cross_attention_mask<T: PartialEq + Copy>(
    prompts: &[&[T]],
    image_token: T,
    num_tiles: &[Vec<usize>],
    max_tiles: usize,
    device: &Device,
) -> Tensor<4, Int> {
    assert_eq!(
        prompts.len(),
        num_tiles.len(),
        "a tile count list per prompt"
    );
    let b = prompts.len();
    let t = prompts.iter().map(|p| p.len()).max().unwrap_or(0);
    let i = num_tiles.iter().map(Vec::len).max().unwrap_or(0);
    let mut mask = vec![0i64; b * t * i * max_tiles];
    for (row, (ids, tiles)) in prompts.iter().zip(num_tiles).enumerate() {
        let spans = mllama_cross_attention_spans(ids, image_token);
        for (image, (span, &n)) in spans.iter().zip(tiles).enumerate() {
            for pos in span.start..span.end.min(t) {
                let at = ((row * t + pos) * i + image) * max_tiles;
                mask[at..at + n.min(max_tiles)].fill(1);
            }
        }
    }
    Tensor::from_data(TensorData::new(mask, [b, t, i, max_tiles]), device)
}

/// Config for Mllama's image processor: the tiles, and the pixels'
/// normalization. Its defaults are Llama 3.2 Vision's
/// `preprocessor_config.json`'s.
#[derive(Config, Debug)]
pub struct MllamaImageProcessorConfig {
    /// A tile's side, in pixels.
    #[config(default = 560)]
    pub tile_size: usize,

    /// The tiles an image is cut into, at most.
    #[config(default = 4)]
    pub max_tiles: usize,

    /// The scale on a pixel's 8-bit values.
    #[config(default = "1.0 / 255.0")]
    pub rescale_factor: f64,

    /// Each channel's mean, after the rescale: CLIP's.
    #[config(default = "[0.48145466, 0.4578275, 0.40821073]")]
    pub image_mean: [f64; 3],

    /// Each channel's standard deviation: CLIP's.
    #[config(default = "[0.26862954, 0.26130258, 0.27577711]")]
    pub image_std: [f64; 3],
}

impl MllamaImageProcessorConfig {
    /// The tile arrangements an image may take, `[rows, columns]` with `rows ·
    /// columns <= max_tiles`, in `transformers`' order: an arrangement's aspect
    /// ratio id is its index here plus one (0 is a padding image's).
    pub fn tile_arrangements(&self) -> Vec<[usize; 2]> {
        let max_tiles = self.max_tiles;
        let mut arrangements = Vec::new();
        for rows in 1..=max_tiles {
            for columns in 1..=max_tiles {
                if rows * columns <= max_tiles {
                    arrangements.push([rows, columns]);
                }
            }
        }
        arrangements
    }

    /// The aspect ratio id of `arrangement` (`[rows, columns]`): its index
    /// among [`tile_arrangements`](Self::tile_arrangements) plus one; `None`
    /// for an arrangement past `max_tiles`.
    pub fn aspect_ratio_id(
        &self,
        arrangement: [usize; 2],
    ) -> Option<usize> {
        self.tile_arrangements()
            .iter()
            .position(|&a| a == arrangement)
            .map(|i| i + 1)
    }

    /// The canvas, `[height, width]` in pixels, an image of `size` (`[height,
    /// width]`) is placed on: of the [`tile_arrangements`](Self::tile_arrangements)
    /// of `tile_size`-pixel tiles, the one whose scale (the smaller of its two
    /// axes') is the least of those at least 1, or, with none, the greatest;
    /// of several, the least area. `transformers`' `get_optimal_tiled_canvas`.
    pub fn canvas(
        &self,
        size: [usize; 2],
    ) -> [usize; 2] {
        let tile = self.tile_size;
        let [h, w] = size.map(|s| s as f64);
        let scored: Vec<([usize; 2], f64)> = self
            .tile_arrangements()
            .into_iter()
            .map(|[rows, columns]| {
                let canvas = [rows * tile, columns * tile];
                let scale_h = canvas[0] as f64 / h;
                let scale_w = canvas[1] as f64 / w;
                (canvas, if scale_w > scale_h { scale_h } else { scale_w })
            })
            .collect();
        let up = scored
            .iter()
            .map(|&(_, s)| s)
            .filter(|&s| s >= 1.0)
            .fold(None, |m: Option<f64>, s| Some(m.map_or(s, |m| m.min(s))));
        let chosen = up.unwrap_or_else(|| {
            scored
                .iter()
                .map(|&(_, s)| s)
                .fold(f64::NEG_INFINITY, f64::max)
        });
        scored
            .into_iter()
            .filter(|&(_, s)| s == chosen)
            .map(|(c, _)| c)
            .min_by_key(|c| c[0] * c[1])
            .expect("a canvas at the chosen scale")
    }

    /// The size, `[height, width]`, an image of `size` is resized to on
    /// `canvas`: each axis's target clipped to `[tile_size, canvas]`, and the
    /// image scaled by the smaller of the two targets' scales, its other axis
    /// floored (at least 1, at most its target). `transformers`'
    /// `get_image_size_fit_to_canvas`.
    pub fn fit_to_canvas(
        &self,
        size: [usize; 2],
        canvas: [usize; 2],
    ) -> [usize; 2] {
        let tile = self.tile_size;
        let [h, w] = size;
        let target_w = w.clamp(tile, canvas[1]);
        let target_h = h.clamp(tile, canvas[0]);
        let scale_h = target_h as f64 / h as f64;
        let scale_w = target_w as f64 / w as f64;
        if scale_w < scale_h {
            let new_h = ((h as f64 * scale_w).floor() as usize).max(1);
            [new_h.min(target_h), target_w]
        } else {
            let new_w = ((w as f64 * scale_h).floor() as usize).max(1);
            [target_h, new_w.min(target_w)]
        }
    }
}

/// A batch of prompts' images, as Mllama's vision encoder takes them.
#[derive(Debug, Clone)]
pub struct MllamaImageInputs {
    /// `[B, I, max_tiles, 3, tile, tile]`: each prompt's images' tiles,
    /// normalized; zeros past an image's tiles and for a padding image.
    pub pixel_values: Tensor<6>,

    /// `[B, I]`: each image's arrangement's aspect ratio id (0, a padding
    /// image).
    pub aspect_ratio_ids: Tensor<2, Int>,

    /// `[B, I, max_tiles]`: 1 at each image's tiles; a padding image's first
    /// tile too, as `transformers`' has it.
    pub aspect_ratio_mask: Tensor<3, Int>,

    /// Each prompt's images' tile counts.
    pub num_tiles: Vec<Vec<usize>>,
}

#[cfg(feature = "images")]
mod pixels {
    use image::{
        DynamicImage,
        imageops::FilterType,
    };

    use super::*;
    use crate::support::images::resize_image_exact;

    impl MllamaImageProcessorConfig {
        /// An image's tiles, `[rows · columns, 3, tile, tile]` values row by
        /// row, and its arrangement `[rows, columns]`: converted to RGB,
        /// resized ([`fit_to_canvas`](Self::fit_to_canvas), bilinear) onto
        /// its [`canvas`](Self::canvas), padded with black at the bottom and
        /// right,
        /// rescaled and normalized per channel, cut into tiles.
        pub fn image_tiles(
            &self,
            image: &DynamicImage,
        ) -> (Vec<f32>, [usize; 2]) {
            let rgb = image.to_rgb8();
            let size = [rgb.height() as usize, rgb.width() as usize];
            let canvas = self.canvas(size);
            let fit = self.fit_to_canvas(size, canvas);
            let rgb = if fit == size {
                rgb
            } else {
                resize_image_exact(&DynamicImage::ImageRgb8(rgb), fit, FilterType::Triangle)
                    .to_rgb8()
            };
            let tile = self.tile_size;
            let arrangement = [canvas[0] / tile, canvas[1] / tile];
            let [rows, columns] = arrangement;
            let mut out = vec![0f32; rows * columns * 3 * tile * tile];
            for c in 0..3 {
                let (mean, std) = (self.image_mean[c], self.image_std[c]);
                let value = |v: u8| ((f64::from(v) * self.rescale_factor - mean) / std) as f32;
                for y in 0..canvas[0] {
                    for x in 0..canvas[1] {
                        let v = if y < fit[0] && x < fit[1] {
                            rgb.get_pixel(x as u32, y as u32)[c]
                        } else {
                            0
                        };
                        let t = (y / tile) * columns + x / tile;
                        out[((t * 3 + c) * tile + y % tile) * tile + x % tile] = value(v);
                    }
                }
            }
            (out, arrangement)
        }

        /// Prompts' images (each prompt's in order) as the vision encoder's
        /// inputs: each image's [`image_tiles`](Self::image_tiles), padded
        /// to `max_tiles` tiles and to the most images of any prompt.
        pub fn process(
            &self,
            images: &[Vec<DynamicImage>],
            device: &Device,
        ) -> MllamaImageInputs {
            let b = images.len();
            let i = images.iter().map(Vec::len).max().unwrap_or(0);
            let tiles = self.max_tiles;
            let per_tile = 3 * self.tile_size * self.tile_size;
            let mut pixels = vec![0f32; b * i * tiles * per_tile];
            let mut ids = vec![0i64; b * i];
            let mut mask = vec![0i64; b * i * tiles];
            let mut num_tiles = Vec::with_capacity(b);
            for (row, prompt) in images.iter().enumerate() {
                let mut counts = Vec::with_capacity(prompt.len());
                for slot in 0..i {
                    mask[(row * i + slot) * tiles] = 1;
                }
                for (slot, image) in prompt.iter().enumerate() {
                    let (values, arrangement) = self.image_tiles(image);
                    let n = arrangement[0] * arrangement[1];
                    let at = (row * i + slot) * tiles;
                    pixels[at * per_tile..(at + n) * per_tile].copy_from_slice(&values);
                    ids[row * i + slot] = self
                        .aspect_ratio_id(arrangement)
                        .expect("a canvas's arrangement is one of its own")
                        as i64;
                    mask[at..at + n].fill(1);
                    counts.push(n);
                }
                num_tiles.push(counts);
            }
            let t = self.tile_size;
            MllamaImageInputs {
                pixel_values: Tensor::from_data(
                    TensorData::new(pixels, [b, i, tiles, 3, t, t]),
                    device,
                ),
                aspect_ratio_ids: Tensor::from_data(TensorData::new(ids, [b, i]), device),
                aspect_ratio_mask: Tensor::from_data(TensorData::new(mask, [b, i, tiles]), device),
                num_tiles,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::support::testing::{
        cpu_device,
        testdata,
    };

    /// The processor fixture's JSON half.
    fn fixture() -> serde_json::Value {
        let path = testdata!("mllama").join("processor.json");
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    fn pair(v: &serde_json::Value) -> [usize; 2] {
        [
            v[0].as_u64().unwrap() as usize,
            v[1].as_u64().unwrap() as usize,
        ]
    }

    /// The arrangements and their ids are `transformers`' for 4 tiles.
    #[test]
    fn test_tile_arrangements() {
        let config = MllamaImageProcessorConfig::new().with_max_tiles(4);
        assert_eq!(
            config.tile_arrangements(),
            [
                [1, 1],
                [1, 2],
                [1, 3],
                [1, 4],
                [2, 1],
                [2, 2],
                [3, 1],
                [4, 1]
            ]
        );
        assert_eq!(config.aspect_ratio_id([2, 2]), Some(6));
        assert_eq!(config.aspect_ratio_id([2, 3]), None);
    }

    /// The canvas and the fitted size of every size on the fixture's grid
    /// are `transformers`', at 560-pixel tiles.
    #[test]
    fn test_canvas_and_fit_are_transformers() {
        let config = MllamaImageProcessorConfig::new()
            .with_max_tiles(4)
            .with_tile_size(560);
        let cases = fixture()["canvas"].as_array().unwrap().clone();
        assert_eq!(cases.len(), 225);
        for case in cases {
            let size = pair(&case["size"]);
            let canvas = config.canvas(size);
            assert_eq!(canvas, pair(&case["canvas"]), "{size:?}");
            assert_eq!(
                config.fit_to_canvas(size, canvas),
                pair(&case["fit"]),
                "{size:?}"
            );
        }
    }

    /// The cross-attention mask of each fixture prompt is the processor's.
    #[test]
    fn test_cross_attention_mask_is_transformers() {
        let device = cpu_device();
        for case in fixture()["cross"].as_array().unwrap() {
            let ids: Vec<i64> = case["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            let tiles: Vec<usize> = case["num_tiles"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            let mask = mllama_cross_attention_mask(
                &[ids.as_slice()],
                128256,
                &[tiles.clone()],
                4,
                &device,
            );
            let want: Vec<i64> = case["mask"]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|row| row.as_array().unwrap().iter())
                .flat_map(|image| image.as_array().unwrap().iter())
                .map(|v| v.as_i64().unwrap())
                .collect();
            assert_eq!(mask.dims(), [1, ids.len(), tiles.len(), 4], "{ids:?}");
            assert_eq!(
                mask.into_data().iter::<i64>().collect::<Vec<_>>(),
                want,
                "{ids:?}"
            );
        }
    }

    /// The fixture's synthetic image, as
    /// `validation/tools/gen_mllama_processor_fixtures.py` draws it: `(7x + 3y,
    /// x * y / 5, 255 - 2x - y)`, each mod 256.
    #[cfg(feature = "images")]
    fn pattern(
        width: u32,
        height: u32,
    ) -> image::DynamicImage {
        image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(width, height, |x, y| {
            let (x, y) = (i64::from(x), i64::from(y));
            let m = |v: i64| v.rem_euclid(256) as u8;
            image::Rgb([m(7 * x + 3 * y), m(x * y / 5), m(255 - 2 * x - y)])
        }))
    }

    /// The fixture's prompts' images through the processor at 56-pixel tiles:
    /// the arrangements, ids and masks are `transformers`' PIL processor's,
    /// and the pixels too, within the resampling's rounding (at most 2 levels
    /// of 255 where an image is resized; exact where it is not).
    #[cfg(feature = "images")]
    #[test]
    fn test_process_is_transformers() {
        let device = cpu_device();
        let banana = crate::support::images::try_open_image(
            bunsen_test_images::ALL
                .iter()
                .find(|i| i.file == "banana.jpg")
                .unwrap()
                .path(),
        )
        .unwrap();
        let images = vec![
            vec![banana, pattern(140, 60)],
            vec![pattern(30, 90), pattern(130, 125)],
        ];
        let config = MllamaImageProcessorConfig::new().with_tile_size(56);
        let got = config.process(&images, &device);
        assert_eq!(got.num_tiles, [vec![4, 3], vec![2, 4]]);
        let fixture = crate::support::testing::ToyFixture::load_io(
            testdata!("mllama").join("processor.safetensors"),
            &device,
        );
        let ints = |t: Tensor<2, Int>| t.into_data().iter::<i64>().collect::<Vec<_>>();
        assert_eq!(
            ints(got.aspect_ratio_ids),
            ints(fixture.int("aspect_ratio_ids"))
        );
        assert_eq!(
            got.aspect_ratio_mask
                .into_data()
                .iter::<i64>()
                .collect::<Vec<_>>(),
            fixture
                .int::<3>("aspect_ratio_mask")
                .into_data()
                .iter::<i64>()
                .collect::<Vec<_>>()
        );
        let want: Tensor<6> = fixture.io("pixel_values");
        // In 8-bit levels: the normalization undone.
        let std = Tensor::<1>::from_floats(config.image_std.map(|s| s as f32), &device)
            .reshape([1, 1, 1, 3, 1, 1])
            * 255.0;
        let levels = |t: Tensor<6>| t * std.clone();
        // `tall` (30 x 90) is not resized: it is exact.
        let diff = (levels(got.pixel_values) - levels(want)).abs();
        let tall = diff.clone().slice([1..2, 0..1]).max().into_scalar::<f32>();
        assert!(tall < 1e-3, "tall: {tall}");
        // The resized images: `image`'s bilinear filter rounds in floats,
        // `PIL`'s in fixed point; measured, a quarter of the pixels a level
        // apart, none more than 2 (worst 2.0, means 0.21 to 0.23 levels).
        for (row, slot, tiles) in [(0, 0, 4), (0, 1, 3), (1, 1, 4)] {
            let d = diff.clone().slice([row..row + 1, slot..slot + 1, 0..tiles]);
            let worst = d.clone().max().into_scalar::<f32>();
            let mean = d.mean().into_scalar::<f32>();
            assert!(
                worst < 2.5 && mean < 0.3,
                "image {row}.{slot}: worst {worst} levels, mean {mean}"
            );
        }
    }

    /// A run of image tokens shares the span after it.
    #[test]
    fn test_cross_attention_spans() {
        assert_eq!(mllama_cross_attention_spans(&[9, 9, 1, 2], 9), [0..4, 1..4]);
        assert_eq!(
            mllama_cross_attention_spans(&[1, 9, 2, 9, 3], 9),
            [1..3, 3..5]
        );
        assert!(mllama_cross_attention_spans(&[1, 2], 9).is_empty());
    }
}
