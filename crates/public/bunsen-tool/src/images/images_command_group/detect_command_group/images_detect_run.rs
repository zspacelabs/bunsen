//! `images detect run`.

use std::path::PathBuf;

use bunsen::{
    errors::{
        BunsenError,
        BunsenResult,
    },
    kits::images::detection::driver::try_detect_files,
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
        DEFAULT_DETECTOR,
        load_detector,
    },
    support::Format,
};

/// Detects objects in image files.
#[derive(clap::Args, Debug)]
pub struct ImagesDetectRunCommand {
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

    /// The checkpoint: a name `images detect list` shows.
    #[arg(long, default_value = DEFAULT_DETECTOR)]
    model: String,

    /// The detection mode: `top-k` or `suppression`.
    ///
    /// The checkpoint's default when not given: a YOLO26 detector's is
    /// `top-k` (its second tower copy), and it has `suppression` (its first);
    /// the earlier YOLO detectors have only `suppression`.
    #[arg(long)]
    mode: Option<String>,

    /// The score a detection must be above.
    ///
    /// The checkpoint's own when not given (0.25 for a YOLO detector).
    #[arg(long)]
    confidence: Option<f64>,

    /// The overlap (`IoU`) above which a box suppresses a weaker one.
    ///
    /// Under suppression; a box suppresses only boxes of its own class. The
    /// checkpoint's own when not given (0.5 for a YOLO detector).
    #[arg(long)]
    overlap: Option<f64>,

    /// The most detections per image: under top-k, the pairs selected.
    ///
    /// The checkpoint's own when not given (1000 for a YOLO detector).
    #[arg(long)]
    max_detections: Option<usize>,

    /// The results' format: YAML, or JSON on one line.
    #[arg(long, value_enum, default_value_t = Format::Yml)]
    format: Format,

    /// The image files (JPEG, PNG or GIF).
    #[arg(required = true)]
    images: Vec<PathBuf>,
}

/// One image's detections, as `images detect run` prints them.
#[derive(Debug, Serialize)]
pub struct ImageObjects {
    /// The image file.
    pub image: String,

    /// The objects in it, best first.
    pub objects: Vec<DetectedObject>,
}

/// One detected object.
#[derive(Debug, Serialize)]
pub struct DetectedObject {
    /// The class's index in the head.
    pub class: usize,

    /// Its readable name, when the checkpoint has labels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,

    /// The detection's score, in `[0, 1]`.
    pub score: f32,

    /// Its box's corners `[x1, y1, x2, y2]`, in the image's pixels.
    #[serde(rename = "box")]
    pub xyxy: [f32; 4],
}

impl ImagesDetectRunCommand {
    /// Detects the images' objects and prints them.
    pub fn run(&self) -> BunsenResult<()> {
        self.logging
            .init(LogPolicy::new(LevelFilter::Warn, LevelFilter::Warn))?;
        let cache = self.cache.init()?;
        let device = self.device.open()?;
        let mut loaded = load_detector(&self.model, &cache, &device, self.precision.load_policy())?;
        let mut detection = loaded.card.detection.take().ok_or_else(|| {
            BunsenError::unsupported(format!("{}: a model with no detection decode", self.model))
        })?;
        if let Some(mode) = &self.mode {
            detection = detection.try_with_default(mode)?;
        }
        let selection = &mut detection.default_mode_mut().selection;
        if let Some(confidence) = self.confidence {
            selection.confidence = confidence;
        }
        if let Some(overlap) = self.overlap {
            selection.overlap = overlap;
        }
        if let Some(max) = self.max_detections {
            selection.max_detections = max;
        }
        loaded.card.detection = Some(detection);
        let found = try_detect_files(loaded.model.as_ref(), &loaded.card, &self.images, &device)?;
        let results: Vec<ImageObjects> = self
            .images
            .iter()
            .zip(found)
            .map(|(image, detections)| ImageObjects {
                image: image.display().to_string(),
                objects: detections
                    .into_iter()
                    .map(|d| DetectedObject {
                        class: d.class,
                        name: d.label,
                        score: d.score,
                        xyxy: d.xyxy,
                    })
                    .collect(),
            })
            .collect();
        print!("{}", self.format.render(&results, "the detections")?);
        Ok(())
    }
}
