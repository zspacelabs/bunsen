//! [`ImageTask`], and each image command's [`ModelTask`] over it.

use std::fmt::Debug;

use bunsen::{
    data::builds::{
        KitFactory,
        kit_named,
    },
    errors::{
        BunsenError,
        BunsenResult,
    },
    kits::images::{
        classification::pretrained::{
            DEFAULT_IMAGE_CLASSIFIER_MODEL,
            image_kit_factories,
        },
        depth::{
            depth_anything::pretrained::DEFAULT_VIDEO_DEPTH_ANYTHING_MODEL,
            pretrained::depth_kit_factories,
            yolo::pretrained::DEFAULT_YOLO_DEPTH_MODEL,
        },
        detection::{
            pretrained::detector_kit_factories,
            yolo::pretrained::DEFAULT_YOLO_DET_MODEL,
        },
        segmentation::{
            pretrained::segmenter_kit_factories,
            yolo::pretrained::DEFAULT_YOLO_SEM_MODEL,
        },
        support::pretrained::DensePredictorKitFactory,
    },
};
use bunsen_app::choose::ModelExample;

use crate::support::ModelTask;

/// An image task with checkpoints of its own: its kits' table, and its run's
/// default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageTask {
    /// Image classification (`images classify`, and `images embed`'s
    /// checkpoints).
    Classify,

    /// Object detection (`images detect`).
    Detect,

    /// Semantic segmentation (`images segment`).
    Segment,

    /// Depth estimation (`images depth`).
    Depth,

    /// Depth estimation over a video's frames (`video depth`): the depth
    /// kits, a video depth model by default.
    VideoDepth,
}

impl ImageTask {
    /// The checkpoint the task's run loads when none is named.
    pub fn default_model(self) -> &'static str {
        match self {
            Self::Classify => DEFAULT_IMAGE_CLASSIFIER_MODEL,
            Self::Detect => DEFAULT_YOLO_DET_MODEL,
            Self::Segment => DEFAULT_YOLO_SEM_MODEL,
            Self::Depth => DEFAULT_YOLO_DEPTH_MODEL,
            Self::VideoDepth => DEFAULT_VIDEO_DEPTH_ANYTHING_MODEL,
        }
    }

    /// The task's kits, in the order a listing shows them.
    ///
    /// # Errors
    /// When a kit's factory doesn't build.
    pub fn kits(self) -> BunsenResult<Vec<Box<dyn KitFactory>>> {
        Ok(match self {
            Self::Classify => image_kit_factories()?
                .into_iter()
                .map(|kit| -> Box<dyn KitFactory> { kit })
                .collect(),
            dense => dense
                .dense_kits()?
                .into_iter()
                .map(|kit| -> Box<dyn KitFactory> { kit })
                .collect(),
        })
    }

    /// A dense task's kits: the detectors', the segmenters' or the depth
    /// estimators' (video depth's too).
    ///
    /// # Errors
    /// [`Unsupported`](bunsen::errors::BunsenErrorCategory::Unsupported) for
    /// classification, whose kits are not dense predictors; when a kit's
    /// factory doesn't build.
    pub fn dense_kits(self) -> BunsenResult<Vec<Box<dyn DensePredictorKitFactory>>> {
        match self {
            Self::Classify => Err(BunsenError::unsupported(
                "the image classifiers are not dense predictors",
            )),
            Self::Detect => detector_kit_factories(),
            Self::Segment => segmenter_kit_factories(),
            Self::Depth | Self::VideoDepth => depth_kit_factories(),
        }
    }
}

/// An image task's `list`, `fetch` and run, over [`ImageTask`]'s kits: one
/// type per command ([`ImagesClassifyTask`], [`ImagesEmbedTask`],
/// [`ImagesDetectTask`], [`ImagesSegmentTask`], [`ImagesDepthTask`]), each
/// a [`ModelTask`] whose families are the task's kits, by name.
pub trait ImagesTaskKind: Debug + Send + Sync + 'static {
    /// The task whose kits the command chooses among.
    const TASK: ImageTask;

    /// The command: `images detect`.
    const COMMAND: &'static str;

    /// Model expressions its runs and fetches take, for their long help.
    const EXAMPLES: &'static [ModelExample];
}

impl<M: ImagesTaskKind> ModelTask for M {
    type Family = &'static str;

    const COMMAND: &'static str = <M as ImagesTaskKind>::COMMAND;
    /// None, so `--model` and `--select` alone choose.
    const DEFAULTS: &'static str = "[]";
    const EXAMPLES: &'static [ModelExample] = <M as ImagesTaskKind>::EXAMPLES;

    fn families() -> BunsenResult<Vec<&'static str>> {
        Ok(M::TASK.kits()?.iter().map(|kit| kit.kit()).collect())
    }

    fn family_name(family: &'static str) -> &'static str {
        family
    }

    /// The name as it is, kept for the process: the kits are read from the
    /// catalog, so [`check_family`](ModelTask::check_family) checks it.
    fn parse_family(name: &str) -> BunsenResult<&'static str> {
        Ok(Box::leak(name.to_string().into_boxed_str()))
    }

    /// Refuses a name that is none of the task's kits.
    fn check_family(family: &'static str) -> BunsenResult<()> {
        Self::family_named(family).map(drop)
    }

    fn kits(family: &'static str) -> BunsenResult<Vec<Box<dyn KitFactory>>> {
        Ok(M::TASK
            .kits()?
            .into_iter()
            .filter(|kit| kit.kit() == family)
            .collect())
    }

    /// The task's default ([`ImageTask::default_model`]); a kit's, the
    /// task's when the kit lists it, else the kit's first listed checkpoint.
    fn default_model(family: Option<&'static str>) -> BunsenResult<String> {
        let default = M::TASK.default_model();
        let Some(family) = family else {
            return Ok(default.to_string());
        };
        let kits = Self::kits(family)?;
        if kit_named(&kits, default).is_some() {
            return Ok(default.to_string());
        }
        let mut rows = Vec::new();
        for kit in &kits {
            rows.extend(kit.rows()?);
        }
        rows.first()
            .map(|(_, row)| row.name.to_string())
            .ok_or_else(|| {
                BunsenError::unsupported(format!("the {family} kit lists no checkpoint"))
            })
    }
}

/// `images classify`.
#[derive(Debug)]
pub struct ImagesClassifyTask;

impl ImagesTaskKind for ImagesClassifyTask {
    const COMMAND: &'static str = "images classify";
    const EXAMPLES: &'static [ModelExample] = &[
        ModelExample {
            model: "resnet50.a1_in1k",
            what: "timm's ResNet-50, its `a1_in1k` weights",
        },
        ModelExample {
            model: "torchvision/resnet50",
            what: "torchvision's ResNet-50",
        },
        ModelExample {
            model: "catalog:timm/resnet50.a1_in1k",
            what: "the same build as the first, by its full name",
        },
    ];
    const TASK: ImageTask = ImageTask::Classify;
}

/// `images embed`: classify's checkpoints.
#[derive(Debug)]
pub struct ImagesEmbedTask;

impl ImagesTaskKind for ImagesEmbedTask {
    const COMMAND: &'static str = "images embed";
    const EXAMPLES: &'static [ModelExample] = &[
        ModelExample {
            model: "resnet50.a1_in1k",
            what: "timm's ResNet-50, its `a1_in1k` weights",
        },
        ModelExample {
            model: "torchvision/resnet50",
            what: "torchvision's ResNet-50",
        },
        ModelExample {
            model: "catalog:timm/resnet50.a1_in1k",
            what: "the same build as the first, by its full name",
        },
    ];
    const TASK: ImageTask = ImageTask::Classify;
}

/// `images detect`.
#[derive(Debug)]
pub struct ImagesDetectTask;

impl ImagesTaskKind for ImagesDetectTask {
    const COMMAND: &'static str = "images detect";
    const EXAMPLES: &'static [ModelExample] = &[
        ModelExample {
            model: "yolov8n",
            what: "Ultralytics' YOLOv8 nano detector",
        },
        ModelExample {
            model: "ultralytics/yolov8n",
            what: "the same build, by its full name",
        },
    ];
    const TASK: ImageTask = ImageTask::Detect;
}

/// `images segment`.
#[derive(Debug)]
pub struct ImagesSegmentTask;

impl ImagesTaskKind for ImagesSegmentTask {
    const COMMAND: &'static str = "images segment";
    const EXAMPLES: &'static [ModelExample] = &[ModelExample {
        model: "yolo26n-sem",
        what: "Ultralytics' YOLO26 nano semantic segmenter",
    }];
    const TASK: ImageTask = ImageTask::Segment;
}

/// `images depth`.
#[derive(Debug)]
pub struct ImagesDepthTask;

impl ImagesTaskKind for ImagesDepthTask {
    const COMMAND: &'static str = "images depth";
    const EXAMPLES: &'static [ModelExample] = &[ModelExample {
        model: "yolo26n-depth",
        what: "Ultralytics' YOLO26 nano depth estimator",
    }];
    const TASK: ImageTask = ImageTask::Depth;
}
