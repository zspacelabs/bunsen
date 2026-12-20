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
        BunsenBlame,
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
use serde::Serialize;

use crate::{
    images::{
        DepthOutput,
        DepthSummary,
        ImageTask,
        ImagesDepthTask,
        load_dense_model,
        output::{
            ImagesRun,
            ImagesRunArgs,
            OutputDir,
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
        if let Some(frames) = loaded.model.dense_frames() {
            return Err(BunsenError::unsupported(format!(
                "{model} is a video depth model, of clips of {frames} frames"
            ))
            .with_blame(BunsenBlame::User)
            .with_help("`video depth run` estimates the depth of a video's frames with it"));
        }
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
        let summary = DepthSummary::try_of(map)?;
        let outputs: BTreeSet<DepthOutput> = self.maps.iter().copied().collect();
        let mut written = vec![];
        if let Some(dir) = map_dir {
            let metadata = [
                ("image", image.display().to_string()),
                ("model", model.to_string()),
            ];
            for output in outputs {
                let path = dir.file(image, output.suffix());
                output.try_write(&path, map, &summary, kind, &metadata)?;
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
