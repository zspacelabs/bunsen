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
    },
    kits::images::{
        depth::driver::{
            DepthMap,
            try_estimate_depth_files,
        },
        support::card::DepthKind,
    },
};
use bunsen_app::{
    choose::run_model_help,
    run::ModelRun,
};
use image::{
    ImageBuffer,
    Luma,
    RgbImage,
};
use serde::Serialize;

use crate::{
    images::{
        ImageTask,
        ImagesDepthTask,
        load_dense_model,
        output::{
            ImagesRun,
            ImagesRunArgs,
            OutputDir,
            write_f32_safetensors,
            write_png,
        },
    },
    support::{
        Format,
        ModelTask,
    },
};

/// Estimates each pixel's depth in image files.
///
/// The depth is the model's kind: in metres, or a relative inverse depth
/// (near large); the summary prints which.
#[derive(clap::Args, Debug)]
#[command(after_long_help = run_model_help(<ImagesDepthTask as ModelTask>::EXAMPLES))]
pub struct ImagesDepthRunCommand {
    #[clap(flatten)]
    run: ImagesRunArgs<ImagesDepthTask>,

    /// The depth map files to write, in `--map-dir`: any of them.
    ///
    /// `png16`: `{image}.depth.png`, a 16-bit greyscale PNG, the image's depth
    /// range (printed) scaled to the whole range of the PNG, near dark, for
    /// every kind of depth (an inverse depth's levels are flipped). `raw`:
    /// `{image}.depth.safetensors`, the depths as the model gives them (its
    /// printed `kind`: metres, or a relative inverse depth, near large), f32,
    /// the tensor `depth` (`[height, width]`). `color`:
    /// `{image}.depth.color.png`, a preview, near bright and warm, far dark
    /// and cool. Without this flag, only the summary is printed: each
    /// image's depth range.
    #[arg(long, value_enum, value_delimiter = ',', requires = "map_dir")]
    maps: Vec<DepthOutput>,

    /// The directory the depth map files go in; made if missing.
    #[arg(long, requires = "maps")]
    map_dir: Option<PathBuf>,

    /// The results' format: YAML, or JSON on one line.
    #[arg(long, value_enum, default_value_t = Format::Yml)]
    format: Format,
}

/// A depth map file `images depth run` writes.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DepthOutput {
    /// A 16-bit greyscale PNG over the image's depth range.
    Png16,

    /// The depths as the model gives them, as safetensors.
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

    /// The kind of depth the model gives: `metric` (metres) or
    /// `relative_inverse` (unitless, near large).
    pub kind: &'static str,

    /// Its depth range, of the `kind`.
    pub depth: DepthSummary,

    /// The depth map files written, by kind (`png16`, `raw`, `color`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub maps: Vec<String>,
}

/// An image's depths, of the model's kind.
#[derive(Debug, Serialize, PartialEq)]
pub struct DepthSummary {
    /// The least: the nearest metric depth, a `png16` map's 0; the farthest
    /// inverse depth, its 65535.
    pub least: f32,

    /// The greatest: the farthest metric depth, a `png16` map's 65535; the
    /// nearest inverse depth, its 0.
    pub greatest: f32,

    /// The mean.
    pub mean: f32,

    /// The median: the middle depth (the upper of the two middle ones for an
    /// even count).
    pub median: f32,
}

/// `map`'s 16-bit levels over the `summary`'s range, near dark: a metric
/// depth's least 0, an inverse depth's greatest 0 (its values negated), so
/// the level grows with distance for every kind.
fn png16_levels(
    map: &DepthMap,
    summary: &DepthSummary,
    kind: DepthKind,
) -> ImageBuffer<Luma<u16>, Vec<u16>> {
    if kind.near_is_large() {
        map.map_values(|v| -v)
            .to_luma16_over([-summary.greatest, -summary.least])
    } else {
        map.to_luma16_over([summary.least, summary.greatest])
    }
}

/// `map`'s colour preview over the `summary`'s range, near bright: an
/// inverse depth's values as they are, a metric depth's inverses.
fn color_preview(
    map: &DepthMap,
    summary: &DepthSummary,
    kind: DepthKind,
) -> RgbImage {
    if kind.near_is_large() {
        map.to_ramp_rgb([summary.least, summary.greatest])
    } else {
        let inverse = map.map_values(|d| d.recip());
        inverse.to_ramp_rgb([summary.greatest.recip(), summary.least.recip()])
    }
}

/// `map`'s summary.
///
/// # Errors
/// For an empty map.
fn summarize(map: &DepthMap) -> BunsenResult<DepthSummary> {
    let (Some([least, greatest]), Some(mean)) = (map.range(), map.mean()) else {
        return Err(BunsenError::constraint("an empty depth map"));
    };
    let mut sorted = map.values().to_vec();
    let middle = sorted.len() / 2;
    let (_, median, _) = sorted.select_nth_unstable_by(middle, f32::total_cmp);
    Ok(DepthSummary {
        least,
        greatest,
        mean: mean as f32,
        median: *median,
    })
}

impl ImagesDepthRunCommand {
    /// Estimates the images' depth and prints its range.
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
        let loaded = load_dense_model(ImageTask::Depth, &model, &cache, &device, policy)?;
        let map_dir = OutputDir::try_open(self.map_dir.as_deref(), &self.run.images, "map files")?;
        let maps = try_estimate_depth_files(
            loaded.model.as_ref(),
            &loaded.card,
            &self.run.images,
            &device,
        )?;
        let kind = loaded.card.try_depth()?.kind;
        let results = self
            .run
            .images
            .iter()
            .zip(maps)
            .map(|(image, map)| self.image_depth(&model, kind, image, &map, map_dir.as_ref()))
            .collect::<BunsenResult<Vec<_>>>()?;
        print!("{}", self.format.render(&results, "the depth maps")?);
        Ok(())
    }

    /// One image's printed depth, its map files written under `--maps`.
    fn image_depth(
        &self,
        model: &str,
        kind: DepthKind,
        image: &Path,
        map: &DepthMap,
        map_dir: Option<&OutputDir>,
    ) -> BunsenResult<ImageDepth> {
        let summary = summarize(map)?;
        let outputs: BTreeSet<DepthOutput> = self.maps.iter().copied().collect();
        let mut written = vec![];
        if let Some(dir) = map_dir {
            for output in &outputs {
                let path = match output {
                    DepthOutput::Png16 => {
                        let path = dir.file(image, ".depth.png");
                        write_png(png16_levels(map, &summary, kind), &path)?;
                        path
                    }
                    DepthOutput::Raw => {
                        let path = dir.file(image, ".depth.safetensors");
                        let mut metadata = vec![
                            ("image", image.display().to_string()),
                            ("model", model.to_string()),
                            ("kind", kind.name().to_string()),
                        ];
                        metadata.extend(kind.unit().map(|unit| ("unit", unit.to_string())));
                        write_f32_safetensors(
                            &path,
                            "depth",
                            map.size().to_vec(),
                            map.values(),
                            &metadata,
                        )?;
                        path
                    }
                    DepthOutput::Color => {
                        let path = dir.file(image, ".depth.color.png");
                        write_png(color_preview(map, &summary, kind), &path)?;
                        path
                    }
                };
                written.push(path.display().to_string());
            }
        }
        Ok(ImageDepth {
            image: image.display().to_string(),
            size: map.size(),
            kind: kind.name(),
            depth: summary,
            maps: written,
        })
    }
}

#[cfg(test)]
mod tests {
    use bunsen::kits::images::support::rendering::ramp_color;

    use super::*;

    /// A 2x3 map, 1 to 4 metres.
    fn map() -> DepthMap {
        DepthMap::new([2, 3], vec![1.0, 2.0, 4.0, 2.0, 1.0, 3.0])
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
        let empty = DepthMap::new([0, 0], vec![]);
        assert!(summarize(&empty).is_err());
    }

    /// The written files read back: the 16-bit PNG's levels, and the raw
    /// depths in metres.
    #[test]
    fn test_map_files_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let m = map();
        let summary = summarize(&m).unwrap();
        let png = dir.path().join("m.depth.png");
        write_png(png16_levels(&m, &summary, DepthKind::Metric), &png).unwrap();
        assert_eq!(
            image::open(&png).unwrap().into_luma16().into_raw(),
            vec![0, 21845, 65535, 21845, 0, 43690]
        );
        let raw = dir.path().join("m.depth.safetensors");
        write_f32_safetensors(&raw, "depth", m.size().to_vec(), m.values(), &[]).unwrap();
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
        assert_eq!(values, m.values());
    }

    /// Near is dark in a `png16` map, and bright in a preview, for both
    /// kinds: a metric map's least depth and an inverse map's greatest
    /// inverse depth are 0 and the warm end. The same scene as inverse
    /// depths (`1 / d`) keeps each pixel's order: farther is a higher level.
    #[test]
    fn test_near_is_dark_for_every_kind() {
        let metric = map();
        let inverse = metric.map_values(|d| d.recip());
        let levels = |m: &DepthMap, kind| {
            let summary = summarize(m).unwrap();
            png16_levels(m, &summary, kind).into_raw()
        };
        assert_eq!(
            levels(&metric, DepthKind::Metric),
            vec![0, 21845, 65535, 21845, 0, 43690]
        );
        let flipped = levels(&inverse, DepthKind::RelativeInverse);
        assert_eq!(
            (flipped[0], flipped[4], flipped[2]),
            (0, 0, 65535),
            "{flipped:?}"
        );
        let order = |v: &[u16]| {
            let mut idx: Vec<usize> = (0..v.len()).collect();
            idx.sort_by_key(|&i| (v[i], i));
            idx
        };
        assert_eq!(order(&flipped), order(&levels(&metric, DepthKind::Metric)));

        let warm = ramp_color(1.0);
        for (m, kind) in [
            (&metric, DepthKind::Metric),
            (&inverse, DepthKind::RelativeInverse),
        ] {
            let preview = color_preview(m, &summarize(m).unwrap(), kind);
            assert_eq!(preview.get_pixel(0, 0).0, warm, "{kind:?}");
            assert_ne!(preview.get_pixel(2, 0).0, warm, "{kind:?}");
        }
    }
}
