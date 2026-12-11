//! [`ImageTask`]: the image tasks, each over its kits' table.

use bunsen::{
    data::{
        builds::KitFactory,
        resources::{
            LoadedResourceSet,
            ResourceCache,
        },
    },
    errors::{
        BunsenError,
        BunsenResult,
    },
    kits::images::{
        classification::pretrained::{
            DEFAULT_IMAGE_CLASSIFIER_MODEL,
            image_kit_factories,
            image_kit_for,
        },
        depth::{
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
        support::pretrained::{
            DensePredictorKitFactory,
            dense_kit_for,
        },
    },
};

use crate::support::{
    ModelFit,
    ModelMenu,
    fetch_fitting,
};

/// An image task with checkpoints of its own: a command group's `list` and
/// `fetch` (and its run's default) read its kits' table through it.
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
}

/// The selection stages every image choice but a build named alone goes
/// through: none, so `--model` and `--select` alone choose.
pub const IMAGES_DEFAULTS: &str = "[]";

impl ImageTask {
    /// The task's name, its command's (`images detect`).
    pub fn name(self) -> &'static str {
        match self {
            Self::Classify => "classify",
            Self::Detect => "detect",
            Self::Segment => "segment",
            Self::Depth => "depth",
        }
    }

    /// The task's menu: every kit's builds, [`IMAGES_DEFAULTS`], and
    /// `default`, [`default_model`](Self::default_model).
    ///
    /// # Errors
    /// As [`kits`](Self::kits) and their rows.
    pub fn menu(self) -> BunsenResult<ModelMenu> {
        let mut builds = Vec::new();
        for kit in self.kits()? {
            builds.extend(kit.rows()?.into_iter().map(|(_, row)| (row, ())));
        }
        Ok(ModelMenu::new(
            format!("images {}", self.name()),
            IMAGES_DEFAULTS,
            self.default_model(),
            builds,
        ))
    }

    /// The checkpoint the task's run loads when none is named.
    pub fn default_model(self) -> &'static str {
        match self {
            Self::Classify => DEFAULT_IMAGE_CLASSIFIER_MODEL,
            Self::Detect => DEFAULT_YOLO_DET_MODEL,
            Self::Segment => DEFAULT_YOLO_SEM_MODEL,
            Self::Depth => DEFAULT_YOLO_DEPTH_MODEL,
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
    /// estimators'.
    ///
    /// # Errors
    /// [`Unsupported`](bunsen::errors::BunsenErrorKind::Unsupported) for
    /// classification, whose kits are not dense predictors; when a kit's
    /// factory doesn't build.
    pub fn dense_kits(self) -> BunsenResult<Vec<Box<dyn DensePredictorKitFactory>>> {
        match self {
            Self::Classify => Err(BunsenError::unsupported(
                "the image classifiers are not dense predictors",
            )),
            Self::Detect => detector_kit_factories(),
            Self::Segment => segmenter_kit_factories(),
            Self::Depth => depth_kit_factories(),
        }
    }

    /// The checkpoint `name`'s files, fetched into `cache` through the kit
    /// it loads through ([`image_kit_for`], [`dense_kit_for`]), held to
    /// `fit` ([`fetch_fitting`]): its id, and the loaded set.
    ///
    /// # Errors
    /// When a kit's factory doesn't build; as [`fetch_fitting`].
    pub fn fetch(
        self,
        name: &str,
        fit: Option<ModelFit>,
        cache: &ResourceCache,
    ) -> BunsenResult<(String, LoadedResourceSet)> {
        match self {
            Self::Classify => {
                let kits = image_kit_factories()?;
                fetch_fitting(image_kit_for(&kits, name), name, fit, cache)
            }
            dense => {
                let kits = dense.dense_kits()?;
                fetch_fitting(dense_kit_for(&kits, name), name, fit, cache)
            }
        }
    }
}
