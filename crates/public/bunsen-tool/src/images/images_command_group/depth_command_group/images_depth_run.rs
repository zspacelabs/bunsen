//! `images depth run`.

use std::{
    collections::BTreeSet,
    path::{
        Path,
        PathBuf,
    },
};

use bunsen::{
    errors::{
        BunsenError,
        BunsenResult,
        sys_at,
    },
    kits::images::depth::driver::{
        DepthMap,
        try_estimate_depth_files,
    },
};
use bunsen_app::{
    cache::WeightsCacheArgs,
    device::BackendArgs,
    logging::{
        LogArgs,
        LogPolicy,
    },
    precision::MinPrecisionArgs,
};
use log::LevelFilter;
use serde::Serialize;

use crate::{
    images::{
        DEFAULT_DEPTH_ESTIMATOR,
        load_depth_estimator,
    },
    support::Format,
};

/// Estimates each pixel's depth in image files, in metres.
#[derive(clap::Args, Debug)]
pub struct ImagesDepthRunCommand {
    #[clap(flatten)]
    logging: LogArgs,

    #[clap(flatten)]
    cache: WeightsCacheArgs,

    /// The device.
    #[clap(flatten)]
    device: BackendArgs,

    /// The narrowest float the checkpoint's weights are placed in.
    #[clap(flatten)]
    precision: MinPrecisionArgs,

    /// The checkpoint: a name `images depth list` shows.
    #[arg(long, default_value = DEFAULT_DEPTH_ESTIMATOR)]
    model: String,

    /// The depth map files to write, in `--map-dir`: any of them.
    ///
    /// `png16`: `{image}.depth.png`, a 16-bit greyscale PNG, the image's depth
    /// range (printed) scaled to the whole range of the PNG, near dark. `raw`:
    /// `{image}.depth.safetensors`, the depths in metres, f32, the tensor
    /// `depth` (`[height, width]`). `color`: `{image}.depth.color.png`, a
    /// preview, near bright and warm, far dark and cool. Without this flag,
    /// only the summary is printed: each image's depth range.
    #[arg(long, value_enum, value_delimiter = ',', requires = "map_dir")]
    maps: Vec<DepthOutput>,

    /// The directory the depth map files go in; made if missing.
    #[arg(long, requires = "maps")]
    map_dir: Option<PathBuf>,

    /// The results' format: YAML, or JSON on one line.
    #[arg(long, value_enum, default_value_t = Format::Yml)]
    format: Format,

    /// The image files (JPEG, PNG or GIF).
    #[arg(required = true)]
    images: Vec<PathBuf>,
}

/// A depth map file `images depth run` writes.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DepthOutput {
    /// A 16-bit greyscale PNG over the image's depth range.
    Png16,

    /// The depths in metres, as safetensors.
    Raw,

    /// A colour preview.
    Color,
}

/// One image's depth, as `images depth run` prints it.
#[derive(Debug, Serialize)]
pub struct ImageDepth {
    /// The image file.
    pub image: String,

    /// Its `[height, width]`: its depth map's.
    pub size: [usize; 2],

    /// Its depth range, in metres.
    pub depth: DepthSummary,

    /// The depth map files written, by kind (`png16`, `raw`, `color`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub maps: Vec<String>,
}

/// An image's depths, in metres.
#[derive(Debug, Serialize, PartialEq)]
pub struct DepthSummary {
    /// The nearest: a `png16` map's 0.
    pub least: f32,

    /// The farthest: a `png16` map's 65535.
    pub greatest: f32,

    /// The mean.
    pub mean: f32,

    /// The median: the middle depth (the upper of the two middle ones for an
    /// even count).
    pub median: f32,
}

/// `map`'s summary.
///
/// # Errors
/// For an empty map.
fn summarize(map: &DepthMap) -> BunsenResult<DepthSummary> {
    let (Some([least, greatest]), Some(mean)) = (map.range(), map.mean()) else {
        return Err(BunsenError::illegal("an empty depth map"));
    };
    let mut sorted = map.values.clone();
    let middle = sorted.len() / 2;
    let (_, median, _) = sorted.select_nth_unstable_by(middle, f32::total_cmp);
    Ok(DepthSummary {
        least,
        greatest,
        mean: mean as f32,
        median: *median,
    })
}

/// `map` over its range `[least, greatest]` as 16-bit levels, the least 0.
fn png16(
    map: &DepthMap,
    summary: &DepthSummary,
) -> image::ImageBuffer<image::Luma<u16>, Vec<u16>> {
    let [h, w] = map.size;
    let span = summary.greatest - summary.least;
    let pixels = map
        .values
        .iter()
        .map(|&d| {
            if span > 0.0 {
                ((d - summary.least) / span * 65535.0).round() as u16
            } else {
                0
            }
        })
        .collect();
    image::ImageBuffer::from_raw(w as u32, h as u32, pixels).expect("a map's pixels")
}

/// The preview's ramp, from far (0) to near (1): a dark blue, a purple, a
/// red, an orange-yellow, a pale yellow.
const RAMP: [[f32; 3]; 5] = [
    [20.0, 24.0, 82.0],
    [120.0, 40.0, 140.0],
    [225.0, 75.0, 70.0],
    [250.0, 180.0, 60.0],
    [252.0, 250.0, 200.0],
];

/// The ramp's colour at `t` in `[0, 1]`, linear between its stops.
fn ramp_color(t: f32) -> [u8; 3] {
    let x = t.clamp(0.0, 1.0) * (RAMP.len() - 1) as f32;
    let i = (x.floor() as usize).min(RAMP.len() - 2);
    let f = x - i as f32;
    std::array::from_fn(|c| (RAMP[i][c] * (1.0 - f) + RAMP[i + 1][c] * f).round() as u8)
}

/// `map`'s preview: each pixel's inverse depth over the image's range of
/// inverse depths, through [`RAMP`]; near bright.
fn color(
    map: &DepthMap,
    summary: &DepthSummary,
) -> image::RgbImage {
    let [h, w] = map.size;
    let (far, near) = (1.0 / summary.greatest, 1.0 / summary.least);
    let span = near - far;
    let pixels = map
        .values
        .iter()
        .flat_map(|&d| {
            ramp_color(if span > 0.0 {
                (1.0 / d - far) / span
            } else {
                1.0
            })
        })
        .collect();
    image::RgbImage::from_raw(w as u32, h as u32, pixels).expect("a map's pixels")
}

/// Encodes `image` as a PNG and writes it at `path`.
fn write_png(
    image: impl Into<image::DynamicImage>,
    path: &Path,
) -> BunsenResult<()> {
    let mut png = Vec::new();
    image
        .into()
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .map_err(|e| BunsenError::internal(format!("encoding {}: {e}", path.display())))?;
    std::fs::write(path, png).map_err(sys_at("write", path))
}

/// Writes `map`'s depths at `path`, as safetensors: the f32 tensor `depth`,
/// `[height, width]`, in metres; its metadata the image and the model.
fn write_raw(
    map: &DepthMap,
    image: &Path,
    model: &str,
    path: &Path,
) -> BunsenResult<()> {
    let bytes: Vec<u8> = map.values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let view =
        safetensors::tensor::TensorView::new(safetensors::Dtype::F32, map.size.to_vec(), &bytes)
            .map_err(|e| BunsenError::internal(format!("the depth map: {e}")))?;
    let metadata = std::collections::HashMap::from([
        ("image".to_string(), image.display().to_string()),
        ("model".to_string(), model.to_string()),
        ("unit".to_string(), "m".to_string()),
    ]);
    let file = safetensors::serialize([("depth", view)], Some(metadata))
        .map_err(|e| BunsenError::internal(format!("the depth map: {e}")))?;
    std::fs::write(path, file).map_err(sys_at("write", path))
}

impl ImagesDepthRunCommand {
    /// Estimates the images' depth and prints its range.
    pub fn run(&self) -> BunsenResult<()> {
        self.logging
            .init(LogPolicy::new(LevelFilter::Warn, LevelFilter::Warn))?;
        let cache = self.cache.init()?;
        let device = self.device.open()?;
        let loaded =
            load_depth_estimator(&self.model, &cache, &device, self.precision.load_policy())?;
        let map_dir = self.map_dir()?;
        let maps =
            try_estimate_depth_files(loaded.model.as_ref(), &loaded.card, &self.images, &device)?;
        let results = self
            .images
            .iter()
            .zip(maps)
            .map(|(image, map)| self.image_depth(image, &map, map_dir.as_deref()))
            .collect::<BunsenResult<Vec<_>>>()?;
        print!("{}", self.format.render(&results, "the depth maps")?);
        Ok(())
    }

    /// The map directory, made, when maps are written; refuses images of one
    /// file stem, whose map files would collide.
    fn map_dir(&self) -> BunsenResult<Option<PathBuf>> {
        let Some(dir) = &self.map_dir else {
            return Ok(None);
        };
        let mut stems = BTreeSet::new();
        for image in &self.images {
            let stem = map_stem(image);
            if !stems.insert(stem.clone()) {
                return Err(BunsenError::illegal(format!(
                    "two images are named {stem:?}: their map files in {} would collide",
                    dir.display()
                )));
            }
        }
        std::fs::create_dir_all(dir).map_err(sys_at("create", dir))?;
        Ok(Some(dir.clone()))
    }

    /// One image's printed depth, its map files written under `--maps`.
    fn image_depth(
        &self,
        image: &Path,
        map: &DepthMap,
        map_dir: Option<&Path>,
    ) -> BunsenResult<ImageDepth> {
        let summary = summarize(map)?;
        let kinds: BTreeSet<DepthOutput> = self.maps.iter().copied().collect();
        let mut written = vec![];
        if let Some(dir) = map_dir {
            let stem = map_stem(image);
            for kind in &kinds {
                let path = match kind {
                    DepthOutput::Png16 => {
                        let path = dir.join(format!("{stem}.depth.png"));
                        write_png(png16(map, &summary), &path)?;
                        path
                    }
                    DepthOutput::Raw => {
                        let path = dir.join(format!("{stem}.depth.safetensors"));
                        write_raw(map, image, &self.model, &path)?;
                        path
                    }
                    DepthOutput::Color => {
                        let path = dir.join(format!("{stem}.depth.color.png"));
                        write_png(color(map, &summary), &path)?;
                        path
                    }
                };
                written.push(path.display().to_string());
            }
        }
        Ok(ImageDepth {
            image: image.display().to_string(),
            size: map.size,
            depth: summary,
            maps: written,
        })
    }
}

/// An image's name in its map files: its file stem.
fn map_stem(image: &Path) -> String {
    image
        .file_stem()
        .map_or_else(|| "image".to_string(), |s| s.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 2x3 map, 1 to 4 metres.
    fn map() -> DepthMap {
        DepthMap {
            size: [2, 3],
            values: vec![1.0, 2.0, 4.0, 2.0, 1.0, 3.0],
        }
    }

    /// The range, the mean, and the upper middle depth.
    #[test]
    fn test_summarize() {
        assert_eq!(
            summarize(&map()).unwrap(),
            DepthSummary {
                least: 1.0,
                greatest: 4.0,
                mean: 13.0 / 6.0,
                median: 2.0,
            }
        );
        let empty = DepthMap {
            size: [0, 0],
            values: vec![],
        };
        assert!(summarize(&empty).is_err());
    }

    /// The 16-bit map spans the range: the least 0, the greatest 65535; a
    /// flat map is all 0.
    #[test]
    fn test_png16_spans_the_range() {
        let m = map();
        let levels = png16(&m, &summarize(&m).unwrap()).into_raw();
        assert_eq!(levels, vec![0, 21845, 65535, 21845, 0, 43690]);
        let flat = DepthMap {
            size: [1, 2],
            values: vec![2.0, 2.0],
        };
        assert_eq!(
            png16(&flat, &summarize(&flat).unwrap()).into_raw(),
            vec![0, 0]
        );
    }

    /// The preview is the ramp's near end at the least depth and its far end
    /// at the greatest.
    #[test]
    fn test_color_near_bright() {
        let m = map();
        let preview = color(&m, &summarize(&m).unwrap());
        assert_eq!(preview.get_pixel(0, 0).0, ramp_color(1.0));
        assert_eq!(preview.get_pixel(2, 0).0, ramp_color(0.0));
        assert_eq!(ramp_color(1.0), [252, 250, 200]);
        assert_eq!(ramp_color(0.0), [20, 24, 82]);
    }

    /// The written files read back: the 16-bit PNG's levels, and the raw
    /// depths in metres.
    #[test]
    fn test_map_files_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let m = map();
        let summary = summarize(&m).unwrap();
        let png = dir.path().join("m.depth.png");
        write_png(png16(&m, &summary), &png).unwrap();
        assert_eq!(
            image::open(&png).unwrap().into_luma16().into_raw(),
            vec![0, 21845, 65535, 21845, 0, 43690]
        );
        let raw = dir.path().join("m.depth.safetensors");
        write_raw(&m, Path::new("m.jpg"), "a/b", &raw).unwrap();
        let bytes = std::fs::read(&raw).unwrap();
        let file = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let depth = file.tensor("depth").unwrap();
        assert_eq!(depth.shape(), [2, 3]);
        let values: Vec<f32> = depth
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(values, m.values);
        assert_eq!(map_stem(Path::new("a/bus.jpg")), "bus");
    }
}
