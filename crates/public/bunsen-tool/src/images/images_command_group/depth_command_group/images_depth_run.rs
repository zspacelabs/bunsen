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
    kits::images::depth::driver::{
        DepthMap,
        try_estimate_depth_files,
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

/// Estimates each pixel's depth in image files, in metres.
#[derive(clap::Args, Debug)]
#[command(after_long_help = run_model_help(<ImagesDepthTask as ModelTask>::EXAMPLES))]
pub struct ImagesDepthRunCommand {
    #[clap(flatten)]
    run: ImagesRunArgs<ImagesDepthTask>,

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
        let results = self
            .run
            .images
            .iter()
            .zip(maps)
            .map(|(image, map)| self.image_depth(&model, image, &map, map_dir.as_ref()))
            .collect::<BunsenResult<Vec<_>>>()?;
        print!("{}", self.format.render(&results, "the depth maps")?);
        Ok(())
    }

    /// One image's printed depth, its map files written under `--maps`.
    fn image_depth(
        &self,
        model: &str,
        image: &Path,
        map: &DepthMap,
        map_dir: Option<&OutputDir>,
    ) -> BunsenResult<ImageDepth> {
        let summary = summarize(map)?;
        let kinds: BTreeSet<DepthOutput> = self.maps.iter().copied().collect();
        let mut written = vec![];
        if let Some(dir) = map_dir {
            for kind in &kinds {
                let path = match kind {
                    DepthOutput::Png16 => {
                        let path = dir.file(image, ".depth.png");
                        write_png(map.to_luma16_over([summary.least, summary.greatest]), &path)?;
                        path
                    }
                    DepthOutput::Raw => {
                        let path = dir.file(image, ".depth.safetensors");
                        write_f32_safetensors(
                            &path,
                            "depth",
                            map.size().to_vec(),
                            map.values(),
                            &[
                                ("image", image.display().to_string()),
                                ("model", model.to_string()),
                                ("unit", "m".to_string()),
                            ],
                        )?;
                        path
                    }
                    DepthOutput::Color => {
                        let path = dir.file(image, ".depth.color.png");
                        // Near bright: the inverse depths over their range.
                        let inverse = map.map_values(|d| d.recip());
                        let range = [summary.greatest.recip(), summary.least.recip()];
                        write_png(inverse.to_ramp_rgb(range), &path)?;
                        path
                    }
                };
                written.push(path.display().to_string());
            }
        }
        Ok(ImageDepth {
            image: image.display().to_string(),
            size: map.size(),
            depth: summary,
            maps: written,
        })
    }
}

#[cfg(test)]
mod tests {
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
        write_png(m.to_luma16_over([summary.least, summary.greatest]), &png).unwrap();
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
}
