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
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
    },
    kits::images::{
        segmentation::driver::{
            ClassMap,
            try_segment_files,
        },
        support::{
            labels::ImageLabelSet,
            rendering::{
                overlay,
                palette_color,
            },
        },
    },
};
use bunsen_app::{
    choose::run_model_help,
    run::ModelRun,
};
use serde::Serialize;

use crate::{
    images::{
        ImageTask,
        ImagesSegmentTask,
        load_dense_model,
        output::{
            ImagesRun,
            ImagesRunArgs,
            OutputDir,
            write_png,
        },
    },
    support::{
        Format,
        ModelTask,
    },
};

/// Labels every pixel of image files with a class.
#[derive(clap::Args, Debug)]
#[command(after_long_help = run_model_help(<ImagesSegmentTask as ModelTask>::EXAMPLES))]
pub struct ImagesSegmentRunCommand {
    #[clap(flatten)]
    run: ImagesRunArgs<ImagesSegmentTask>,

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

/// The classes present in `map`, the largest first (ties by index), named by
/// `labels`.
fn class_shares(
    map: &ClassMap,
    labels: Option<&ImageLabelSet>,
    colors: bool,
) -> Vec<ClassShare> {
    let total = map.indices.values().len().max(1) as f32;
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

impl ImagesSegmentRunCommand {
    /// Segments the images and prints their classes.
    pub fn run(&self) -> BunsenResult<()> {
        let Some(ImagesRun {
            run:
                ModelRun {
                    cache,
                    device,
                    policy,
                },
            model,
        }) = self.run.start()?
        else {
            return Ok(());
        };
        let loaded = load_dense_model(ImageTask::Segment, &model, &cache, &device, policy)?;
        let map_dir = OutputDir::try_open(self.map_dir.as_deref(), &self.run.images, "map files")?;
        let maps = try_segment_files(
            loaded.model.as_ref(),
            &loaded.card,
            &self.run.images,
            &device,
        )?;
        let results = self
            .run
            .images
            .iter()
            .zip(maps)
            .map(|(image, map)| {
                self.image_classes(image, &map, loaded.card.labels.as_ref(), map_dir.as_ref())
            })
            .collect::<BunsenResult<Vec<_>>>()?;
        print!("{}", self.format.render(&results, "the class maps")?);
        Ok(())
    }

    /// One image's printed classes, its map files written under `--maps`.
    fn image_classes(
        &self,
        image: &Path,
        map: &ClassMap,
        labels: Option<&ImageLabelSet>,
        map_dir: Option<&OutputDir>,
    ) -> BunsenResult<ImageClassMap> {
        let kinds: BTreeSet<MapOutput> = self.maps.iter().copied().collect();
        let colors = kinds.contains(&MapOutput::Color) || kinds.contains(&MapOutput::Overlay);
        let mut written = vec![];
        if let Some(dir) = map_dir {
            for kind in &kinds {
                let path = match kind {
                    MapOutput::Index => {
                        let path = dir.file(image, ".classes.png");
                        write_png(map.indices.to_index_image(map.classes), &path)?;
                        path
                    }
                    MapOutput::Color => {
                        let path = dir.file(image, ".colors.png");
                        write_png(map.indices.to_palette_rgb(), &path)?;
                        path
                    }
                    MapOutput::Overlay => {
                        let path = dir.file(image, ".overlay.png");
                        let source = image::open(image)
                            .or_category_with(BunsenErrorCategory::Malformed, || {
                                image.display().to_string()
                            })?
                            .into_rgb8();
                        write_png(overlay(map.indices.to_palette_rgb(), &source), &path)?;
                        path
                    }
                };
                written.push(path.display().to_string());
            }
        }
        Ok(ImageClassMap {
            image: image.display().to_string(),
            size: map.indices.size(),
            maps: written,
            classes: class_shares(map, labels, colors),
        })
    }
}

#[cfg(test)]
mod tests {
    use bunsen::kits::images::support::source_map::SourceMap;

    use super::*;

    /// A 2x3 map of three classes.
    fn map() -> ClassMap {
        ClassMap {
            classes: 3,
            indices: SourceMap::new([2, 3], vec![2, 2, 0, 2, 0, 2]),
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

    /// The map files read back: the index map as the classes, the colour
    /// map as the palette.
    #[test]
    fn test_map_files_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let m = map();
        let index = dir.path().join("m.classes.png");
        write_png(m.indices.to_index_image(m.classes), &index).unwrap();
        assert_eq!(
            image::open(&index).unwrap().into_luma8().into_raw(),
            m.indices
                .values()
                .iter()
                .map(|&i| i as u8)
                .collect::<Vec<_>>()
        );
        let colors = dir.path().join("m.colors.png");
        write_png(m.indices.to_palette_rgb(), &colors).unwrap();
        assert_eq!(
            image::open(&colors).unwrap().into_rgb8(),
            m.indices.to_palette_rgb()
        );
    }
}
