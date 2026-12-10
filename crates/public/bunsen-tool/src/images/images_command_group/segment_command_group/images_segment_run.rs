//! `images segment run`.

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
    kits::images::{
        segmentation::driver::{
            ClassMap,
            try_segment_files,
        },
        support::labels::ImageLabelSet,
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
        DEFAULT_SEGMENTER,
        load_segmenter,
    },
    support::Format,
};

/// Labels every pixel of image files with a class.
#[derive(clap::Args, Debug)]
pub struct ImagesSegmentRunCommand {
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

    /// The checkpoint: a name `images segment list` shows.
    #[arg(long, default_value = DEFAULT_SEGMENTER)]
    model: String,

    /// The class map files to write, in `--map-dir`: any of them.
    ///
    /// `index`: `{image}.classes.png`, each pixel its class index (8-bit;
    /// 16-bit past 256 classes). `color`: `{image}.colors.png`, each class a
    /// colour of the printed palette. `overlay`: `{image}.overlay.png`, the
    /// colours blended half over the image. Without this flag, only the summary
    /// is printed: each image's classes, with their pixel counts.
    #[arg(long, value_enum, value_delimiter = ',', requires = "map_dir")]
    maps: Vec<MapOutput>,

    /// The directory the class map files go in; made if missing.
    #[arg(long, requires = "maps")]
    map_dir: Option<PathBuf>,

    /// The results' format: YAML, or JSON on one line.
    #[arg(long, value_enum, default_value_t = Format::Yml)]
    format: Format,

    /// The image files (JPEG, PNG or GIF).
    #[arg(required = true)]
    images: Vec<PathBuf>,
}

/// A class map file `images segment run` writes.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MapOutput {
    /// Each pixel its class index.
    Index,

    /// Each pixel its class's palette colour.
    Color,

    /// The palette colours blended half over the image.
    Overlay,
}

/// One image's class map, as `images segment run` prints it.
#[derive(Debug, Serialize)]
pub struct ImageClassMap {
    /// The image file.
    pub image: String,

    /// Its `[height, width]`: its class map's.
    pub size: [usize; 2],

    /// The class map files written, by kind (`index`, `color`, `overlay`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub maps: Vec<String>,

    /// The classes present, the largest first.
    pub classes: Vec<ClassShare>,
}

/// One class's share of an image.
#[derive(Debug, Serialize)]
pub struct ClassShare {
    /// The class's index: its value in the class map.
    pub class: usize,

    /// Its readable name, when the checkpoint has labels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,

    /// Its pixels.
    pub pixels: usize,

    /// Its share of the image, in `[0, 1]`.
    pub share: f32,

    /// Its palette colour, `[r, g, b]`, when colours are written.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color: Option<[u8; 3]>,
}

/// Class `index`'s palette colour: hues a golden angle apart, so neighbouring
/// indices differ, at a fixed saturation and value.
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

/// The classes present in `map`, the largest first (ties by index), named by
/// `labels`.
fn class_shares(
    map: &ClassMap,
    labels: Option<&ImageLabelSet>,
    colors: bool,
) -> Vec<ClassShare> {
    let total = map.indices.len().max(1) as f32;
    let mut present: Vec<(usize, usize)> = map
        .counts()
        .into_iter()
        .enumerate()
        .filter(|&(_, n)| n > 0)
        .collect();
    present.sort_by_key(|&(class, n)| (std::cmp::Reverse(n), class));
    present
        .into_iter()
        .map(|(class, pixels)| ClassShare {
            class,
            name: labels
                .filter(|l| class < l.len())
                .map(|l| l.name(class).to_string()),
            pixels,
            share: pixels as f32 / total,
            color: colors.then(|| palette_color(class)),
        })
        .collect()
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

/// `map`'s pixels as palette colours.
fn color_map(map: &ClassMap) -> image::RgbImage {
    let [h, w] = map.size;
    let pixels = map
        .indices
        .iter()
        .flat_map(|&i| palette_color(i as usize))
        .collect();
    image::RgbImage::from_raw(w as u32, h as u32, pixels).expect("a map's pixels")
}

/// `map`'s palette colours blended half over `image` (its size).
fn overlay(
    image: &image::RgbImage,
    map: &ClassMap,
) -> image::RgbImage {
    let mut out = color_map(map);
    for (o, p) in out.pixels_mut().zip(image.pixels()) {
        for c in 0..3 {
            o.0[c] = ((u16::from(o.0[c]) + u16::from(p.0[c])).div_ceil(2)) as u8;
        }
    }
    out
}

impl ImagesSegmentRunCommand {
    /// Segments the images and prints their classes.
    pub fn run(&self) -> BunsenResult<()> {
        self.logging
            .init(LogPolicy::new(LevelFilter::Warn, LevelFilter::Warn))?;
        let cache = self.cache.init()?;
        let device = self.device.open()?;
        let loaded = load_segmenter(&self.model, &cache, &device, self.precision.load_policy())?;
        let map_dir = self.map_dir()?;
        let maps = try_segment_files(loaded.model.as_ref(), &loaded.card, &self.images, &device)?;
        let results = self
            .images
            .iter()
            .zip(maps)
            .map(|(image, map)| {
                self.image_classes(image, &map, loaded.card.labels.as_ref(), map_dir.as_deref())
            })
            .collect::<BunsenResult<Vec<_>>>()?;
        print!("{}", self.format.render(&results, "the class maps")?);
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

    /// One image's printed classes, its map files written under `--maps`.
    fn image_classes(
        &self,
        image: &Path,
        map: &ClassMap,
        labels: Option<&ImageLabelSet>,
        map_dir: Option<&Path>,
    ) -> BunsenResult<ImageClassMap> {
        let kinds: BTreeSet<MapOutput> = self.maps.iter().copied().collect();
        let colors = kinds.contains(&MapOutput::Color) || kinds.contains(&MapOutput::Overlay);
        let mut written = vec![];
        if let Some(dir) = map_dir {
            let stem = map_stem(image);
            let [h, w] = map.size;
            for kind in &kinds {
                let path = match kind {
                    MapOutput::Index => {
                        let path = dir.join(format!("{stem}.classes.png"));
                        if map.classes <= 256 {
                            let pixels = map.indices.iter().map(|&i| i as u8).collect();
                            write_png(
                                image::GrayImage::from_raw(w as u32, h as u32, pixels)
                                    .expect("a map's pixels"),
                                &path,
                            )?;
                        } else {
                            let pixels = map.indices.iter().map(|&i| i as u16).collect();
                            write_png(
                                image::ImageBuffer::<image::Luma<u16>, _>::from_raw(
                                    w as u32, h as u32, pixels,
                                )
                                .expect("a map's pixels"),
                                &path,
                            )?;
                        }
                        path
                    }
                    MapOutput::Color => {
                        let path = dir.join(format!("{stem}.colors.png"));
                        write_png(color_map(map), &path)?;
                        path
                    }
                    MapOutput::Overlay => {
                        let path = dir.join(format!("{stem}.overlay.png"));
                        let source = image::open(image)
                            .map_err(|e| {
                                BunsenError::invalid_resource(format!("{}: {e}", image.display()))
                            })?
                            .into_rgb8();
                        write_png(overlay(&source, map), &path)?;
                        path
                    }
                };
                written.push(path.display().to_string());
            }
        }
        Ok(ImageClassMap {
            image: image.display().to_string(),
            size: map.size,
            maps: written,
            classes: class_shares(map, labels, colors),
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

    /// A 2x3 map of three classes.
    fn map() -> ClassMap {
        ClassMap {
            size: [2, 3],
            classes: 3,
            indices: vec![2, 2, 0, 2, 0, 2],
        }
    }

    /// The classes present, largest first, named and shared; an absent class
    /// is left out.
    #[test]
    fn test_class_shares() {
        let labels = ImageLabelSet::try_parse("road\ntree\nsky\n", None).unwrap();
        let shares = class_shares(&map(), Some(&labels), true);
        let summary: Vec<(usize, Option<&str>, usize)> = shares
            .iter()
            .map(|s| (s.class, s.name.as_deref(), s.pixels))
            .collect();
        assert_eq!(summary, vec![(2, Some("sky"), 4), (0, Some("road"), 2)]);
        assert!((shares[0].share - 4.0 / 6.0).abs() < 1e-6);
        assert_eq!(shares[0].color, Some(palette_color(2)));
        assert!(class_shares(&map(), None, false)[0].color.is_none());
    }

    /// The palette's first colours are distinct, and class 0 is a red.
    #[test]
    fn test_palette_colors_differ() {
        let colors: BTreeSet<[u8; 3]> = (0..19).map(palette_color).collect();
        assert_eq!(colors.len(), 19);
        assert_eq!(palette_color(0), [242, 85, 85]);
    }

    /// A written index map reads back as the classes; the colour map and the
    /// overlay are the palette, and its half blend over the image.
    #[test]
    fn test_map_files_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.png");
        let m = map();
        write_png(
            image::GrayImage::from_raw(3, 2, m.indices.iter().map(|&i| i as u8).collect()).unwrap(),
            &path,
        )
        .unwrap();
        assert_eq!(
            image::open(&path).unwrap().into_luma8().into_raw(),
            vec![2, 2, 0, 2, 0, 2]
        );
        let colors = color_map(&m);
        assert_eq!(colors.get_pixel(0, 0).0, palette_color(2));
        let black = image::RgbImage::new(3, 2);
        let blended = overlay(&black, &m);
        assert_eq!(
            blended.get_pixel(2, 0).0,
            palette_color(0).map(|c| c.div_ceil(2))
        );
        assert_eq!(map_stem(Path::new("a/bus.jpg")), "bus");
    }
}
