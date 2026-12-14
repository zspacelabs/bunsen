//! What a pretrained image model comes with: its eval transform, labels and
//! decode.

use alloc::{
    string::String,
    vec,
    vec::Vec,
};

use super::{
    labels::ImageLabelSet,
    transform::ImageEvalTransformConfig,
};
use crate::{
    errors::{
        BunsenResult,
        ConstraintError,
        WithOkOrPanic,
    },
    ops::images::boxes::{
        BoxDecodeConfig,
        BoxSelectionConfig,
    },
};

/// One way a dense detector's outputs become detections: which of its
/// [`DenseMaps`](super::dense::DenseMaps) sets are its boxes and its class
/// scores, how the boxes decode, and how detections are selected. The class
/// maps' values are logits: a sigmoid makes each class's score.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageDetectionMode {
    /// The mode's name, by which a caller chooses it (`suppression`,
    /// `top-k`).
    pub name: String,

    /// The set of raw box maps.
    pub box_set: String,

    /// The set of raw class maps (logits).
    pub class_set: String,

    /// How the box maps decode.
    pub decode: BoxDecodeConfig,

    /// How detections are selected.
    pub selection: BoxSelectionConfig,

    /// The sets an instance mask per detection is made from, for a
    /// segmenting detector; `None` for boxes alone.
    pub masks: Option<DetectionMaskSets>,
}

/// A segmenting detector's mask sets: each detection's mask is its point's
/// coefficients over the prototypes
/// ([`assemble_masks`](crate::ops::images::masks::assemble_masks)).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetectionMaskSets {
    /// The set of per-level mask-coefficient maps (`[batch, c, h_l, w_l]`).
    pub coefficients: String,

    /// The set of the prototype map: one, `[batch, c, h_p, w_p]`.
    pub prototypes: String,
}

/// How a dense detector's outputs become detections: its modes, the first
/// the default. A detector trained one way has one; one with a tower copy
/// per selection (`YOLO26`'s: suppression on one copy, top-k on another) has
/// one per copy.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageDetectionCard {
    /// The modes, the default first; never empty, the names distinct.
    pub modes: Vec<ImageDetectionMode>,
}

impl ImageDetectionCard {
    /// A card of one mode.
    pub fn single(mode: ImageDetectionMode) -> Self {
        Self { modes: vec![mode] }
    }

    /// The default mode: the first.
    ///
    /// # Errors
    /// A [`ConstraintError`] on `modes` for a card of none, which no
    /// constructor makes (the field is public).
    pub fn try_default_mode(&self) -> BunsenResult<&ImageDetectionMode> {
        self.modes
            .first()
            .ok_or_else(|| ConstraintError::zero_or_empty("ImageDetectionCard", "modes").into())
    }

    /// The default mode: the first.
    ///
    /// # Panics
    /// As [`try_default_mode`](Self::try_default_mode) errs.
    pub fn default_mode(&self) -> &ImageDetectionMode {
        self.try_default_mode().ok_or_panic()
    }

    /// The default mode, mutably: a caller adjusting its selection.
    ///
    /// # Errors
    /// As [`try_default_mode`](Self::try_default_mode).
    pub fn try_default_mode_mut(&mut self) -> BunsenResult<&mut ImageDetectionMode> {
        self.modes
            .first_mut()
            .ok_or_else(|| ConstraintError::zero_or_empty("ImageDetectionCard", "modes").into())
    }

    /// The default mode, mutably: a caller adjusting its selection.
    ///
    /// # Panics
    /// As [`try_default_mode`](Self::try_default_mode) errs.
    pub fn default_mode_mut(&mut self) -> &mut ImageDetectionMode {
        self.try_default_mode_mut().ok_or_panic()
    }

    /// The modes' names, the default first.
    pub fn mode_names(&self) -> Vec<&str> {
        self.modes.iter().map(|m| m.name.as_str()).collect()
    }

    /// The card with the mode `name` its default, the others after it in
    /// their order.
    ///
    /// # Errors
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal) for a name of no
    /// mode, naming the modes there are.
    pub fn try_with_default(
        mut self,
        name: &str,
    ) -> crate::errors::BunsenResult<Self> {
        let Some(at) = self.modes.iter().position(|m| m.name == name) else {
            return Err(crate::errors::ConstraintError::custom(
                "ImageDetectionCard",
                "modes",
                alloc::format!("no mode {name:?}: the modes are {:?}", self.mode_names()),
            )
            .into());
        };
        let mode = self.modes.remove(at);
        self.modes.insert(0, mode);
        Ok(self)
    }
}

/// How a semantic segmenter's outputs become class maps: which of its
/// [`DenseMaps`](super::dense::DenseMaps) sets holds its per-class logits
/// ([`try_class_map`](crate::ops::images::class_maps::try_class_map)).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageSegmentationCard {
    /// The set of the class-logit map: one, `[batch, classes, h, w]`.
    pub class_set: String,
}

/// How a depth model's outputs become depth maps: which of its
/// [`DenseMaps`](super::dense::DenseMaps) sets holds its depth, and how its
/// reference resizes it to the source
/// ([`try_maps_to_source`](crate::ops::images::source_maps::try_maps_to_source)).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageDepthCard {
    /// The set of the depth map: one, `[batch, 1, h, w]`, in metres.
    pub depth_set: String,

    /// Whether the resizes to the input and the source align corners (rather
    /// than place half-pixel centres).
    pub align_corners: bool,
}

/// The key of a classifier's label set (its synsets) in an image build's
/// resource set.
pub const LABELS: &str = "labels";

/// The key of the synsets' lemmas, their readable names, in an image build's
/// resource set.
pub const LABEL_NAMES: &str = "label_names";

/// The key of an image build's stated eval transform: an
/// [`ImageEvalTransformConfig`], as it serializes.
pub const EVAL_TRANSFORM: &str = "eval_transform";

/// What a pretrained image model comes with, beside its weights: the eval
/// transform its images go through, the labels of its classes, and, for a
/// detector or a semantic segmenter, how its outputs become detections or
/// class maps.
///
/// A build states them: its [`EVAL_TRANSFORM`] argument, else its timm
/// `config.json`'s `pretrained_cfg` (bound as `config`), else the transform's
/// defaults; its [`LABELS`] and [`LABEL_NAMES`] resources, else no labels.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageModelCard {
    /// The eval transform the model's images go through.
    pub transform: ImageEvalTransformConfig,

    /// The classes' labels, when the build binds them.
    pub labels: Option<ImageLabelSet>,

    /// A detector's decode and selection; `None` for other models.
    pub detection: Option<ImageDetectionCard>,

    /// A semantic segmenter's class maps; `None` for other models.
    pub segmentation: Option<ImageSegmentationCard>,

    /// A depth model's depth maps; `None` for other models.
    pub depth: Option<ImageDepthCard>,
}

impl ImageModelCard {
    /// A card with `transform` and no labels.
    pub fn new(transform: ImageEvalTransformConfig) -> Self {
        Self {
            transform,
            labels: None,
            detection: None,
            segmentation: None,
            depth: None,
        }
    }

    /// The card with `detection`.
    pub fn with_detection(
        self,
        detection: Option<ImageDetectionCard>,
    ) -> Self {
        Self { detection, ..self }
    }

    /// The card with `segmentation`.
    pub fn with_segmentation(
        self,
        segmentation: Option<ImageSegmentationCard>,
    ) -> Self {
        Self {
            segmentation,
            ..self
        }
    }

    /// The card with `depth`.
    pub fn with_depth(
        self,
        depth: Option<ImageDepthCard>,
    ) -> Self {
        Self { depth, ..self }
    }

    /// The card with `labels`.
    pub fn with_labels(
        self,
        labels: Option<ImageLabelSet>,
    ) -> Self {
        Self { labels, ..self }
    }

    /// The card a build states: its [`EVAL_TRANSFORM`] argument, else its
    /// loaded timm `config.json`'s (`config`), else the transform's defaults;
    /// and its loaded [`LABELS`] and [`LABEL_NAMES`] files, else no labels.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    /// An [`EVAL_TRANSFORM`] that does not deserialize or validate; a
    /// `config.json` that is not timm's, or states a transform bunsen does
    /// not build
    /// ([`eval_transform_config`](super::timm::interop::TimmPretrainedCfgMirror::eval_transform_config));
    /// a label
    /// file that does not read or parse
    /// ([`ImageLabelSet::try_from_files`]); [`LABEL_NAMES`] without
    /// [`LABELS`], [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource).
    #[cfg(feature = "cache")]
    pub fn try_from_build(
        model: &crate::data::builds::BuildRef,
        loaded: &crate::data::resources::LoadedResourceSet,
    ) -> crate::errors::BunsenResult<Self> {
        use crate::errors::BunsenError;

        let transform = match model.stated::<ImageEvalTransformConfig>(EVAL_TRANSFORM)? {
            Some(transform) => transform,
            None => match loaded.get(crate::data::builds::CONFIG) {
                Some(config) => super::timm::interop::timm_model_config_from_path(&config.path)?
                    .pretrained_cfg
                    .eval_transform_config()?,
                None => ImageEvalTransformConfig::new(),
            },
        };
        transform.try_validate()?;
        let names = loaded.get(LABEL_NAMES).map(|r| &r.path);
        let labels = match loaded.get(LABELS) {
            Some(synsets) => Some(ImageLabelSet::try_from_files(&synsets.path, names)?),
            None if names.is_some() => {
                return Err(BunsenError::invalid_resource(format!(
                    "{}: binds {LABEL_NAMES} without {LABELS}",
                    model.id()
                )));
            }
            None => None,
        };
        Ok(Self {
            transform,
            labels,
            detection: None,
            segmentation: None,
            depth: None,
        })
    }

    /// The card, checked against a head of `n_classes` classes: its labels,
    /// when it has some, name each class.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    /// [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource)
    /// for labels of another count (a build binding the wrong `ImageNet`
    /// subset).
    pub fn try_for_classes(
        self,
        n_classes: usize,
    ) -> crate::errors::BunsenResult<Self> {
        match &self.labels {
            Some(labels) if labels.len() != n_classes => {
                Err(crate::errors::BunsenError::invalid_resource(format!(
                    "{} labels for a head of {n_classes} classes",
                    labels.len()
                )))
            }
            _ => Ok(self),
        }
    }
}

/// A pretrained image model as a factory loads it: the model and its
/// [`ImageModelCard`].
///
/// A kit's construct, for every image kit: the model is whatever Module the
/// kit builds.
#[derive(Debug, Clone)]
pub struct ImageModelConstruct<M> {
    /// The model, its weights loaded.
    pub model: M,

    /// The model's card: its eval transform, its labels, and its task's
    /// decode (a detector's, a segmenter's, a depth model's), if any.
    pub card: ImageModelCard,
}

#[cfg(all(test, feature = "cache"))]
mod tests {
    use std::{
        collections::BTreeMap,
        path::Path,
    };

    use super::*;
    use crate::{
        data::{
            builds::BuildRef,
            resources::{
                LoadedResourceSet,
                Provenance,
                ResolvedResource,
                ResourceSet,
            },
        },
        errors::testing::ErrorMatcher,
    };

    /// A card's first mode is its default; another, named, takes its place,
    /// the rest keeping their order; a name of no mode is refused, naming the
    /// modes.
    #[test]
    fn test_detection_modes() {
        use crate::ops::images::boxes::{
            BoxDistanceEncoding,
            BoxSelectionMode,
        };
        let mode = |name: &str| ImageDetectionMode {
            name: name.into(),
            box_set: alloc::format!("{name}-boxes"),
            class_set: alloc::format!("{name}-classes"),
            decode: BoxDecodeConfig::new(BoxDistanceEncoding::Direct),
            selection: BoxSelectionConfig::new().with_mode(BoxSelectionMode::TopK),
            masks: None,
        };
        let card = ImageDetectionCard {
            modes: vec![mode("top-k"), mode("suppression"), mode("other")],
        };
        assert_eq!(card.default_mode().name, "top-k");
        assert_eq!(card.mode_names(), vec!["top-k", "suppression", "other"]);
        let swapped = card.clone().try_with_default("other").unwrap();
        assert_eq!(swapped.mode_names(), vec!["other", "top-k", "suppression"]);
        assert_eq!(swapped.default_mode().box_set, "other-boxes");
        ErrorMatcher::illegal()
            .message_contains("\"top-k\", \"suppression\", \"other\"")
            .assert_err(&card.clone().try_with_default("nms"));
        let single = ImageDetectionCard::single(mode("suppression"));
        assert_eq!(single.mode_names(), vec!["suppression"]);
        let mut empty = ImageDetectionCard { modes: vec![] };
        ErrorMatcher::illegal()
            .constraint("ImageDetectionCard", "modes")
            .assert_err(&empty.try_default_mode());
        ErrorMatcher::illegal()
            .constraint("ImageDetectionCard", "modes")
            .assert_err(&empty.try_default_mode_mut());
    }

    /// Labels must name the head's classes; a card without labels fits any
    /// head.
    #[test]
    fn test_try_for_classes() {
        let card = ImageModelCard::new(ImageEvalTransformConfig::new());
        assert!(card.clone().try_for_classes(7).is_ok());
        let labelled =
            card.with_labels(Some(ImageLabelSet::try_parse("n01\nn02\n", None).unwrap()));
        assert!(labelled.clone().try_for_classes(2).is_ok());
        ErrorMatcher::invalid_resource()
            .message_contains("2 labels for a head of 1000 classes")
            .assert_err(&labelled.try_for_classes(1000));
    }

    /// A loaded set of the given parts, by key.
    fn loaded(parts: &[(&str, &Path)]) -> LoadedResourceSet {
        LoadedResourceSet {
            map: ResourceSet::given("labels", LABELS, parts[0].1),
            parts: parts
                .iter()
                .map(|(key, path)| {
                    (
                        key.to_string(),
                        ResolvedResource {
                            path: path.to_path_buf(),
                            provenance: Provenance::LocalDir,
                        },
                    )
                })
                .collect::<BTreeMap<_, _>>(),
        }
    }

    /// A synsets file and a lemmas file of two classes, under `dir`.
    fn label_files(dir: &std::path::Path) -> (std::path::PathBuf, std::path::PathBuf) {
        let synsets = dir.join("synsets.txt");
        std::fs::write(&synsets, "n1\nn2\n").unwrap();
        let lemmas = dir.join("lemmas.txt");
        std::fs::write(&lemmas, "n1\tone\nn2\ttwo\n").unwrap();
        (synsets, lemmas)
    }

    /// A build that states nothing has the transform's defaults.
    #[test]
    fn test_try_from_build_defaults_the_transform() {
        let dir = tempfile::tempdir().unwrap();
        let (synsets, lemmas) = label_files(dir.path());
        let build = BuildRef::from(ResourceSet::given("mine", "checkpoint", &synsets));

        let card = ImageModelCard::try_from_build(
            &build,
            &loaded(&[(LABELS, &synsets), (LABEL_NAMES, &lemmas)]),
        )
        .unwrap();
        assert_eq!(card.transform, ImageEvalTransformConfig::new());
    }

    /// A build's label files, when bound, are read; unbound, the card has no
    /// labels.
    #[test]
    fn test_try_from_build_reads_bound_labels() {
        let dir = tempfile::tempdir().unwrap();
        let (synsets, lemmas) = label_files(dir.path());
        let build = BuildRef::from(ResourceSet::given("mine", "checkpoint", &synsets));

        let card = ImageModelCard::try_from_build(
            &build,
            &loaded(&[(LABELS, &synsets), (LABEL_NAMES, &lemmas)]),
        )
        .unwrap();
        let labels = card.labels.unwrap();
        assert_eq!(labels.name(1), "two");

        let unlabeled =
            ImageModelCard::try_from_build(&build, &loaded(&[("checkpoint", &synsets)])).unwrap();
        assert_eq!(unlabeled.labels, None);
    }

    /// A bound timm `config.json` states the transform.
    #[test]
    fn test_try_from_build_reads_a_timm_config() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(
            &config,
            r#"{"architecture": "resnet50", "num_classes": 1000, "num_features": 2048,
                "pretrained_cfg": {"input_size": [3, 160, 160], "interpolation": "bilinear",
                "crop_pct": 0.95, "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]}}"#,
        )
        .unwrap();
        let build = BuildRef::from(ResourceSet::given("mine", "checkpoint", &config));
        let card = ImageModelCard::try_from_build(
            &build,
            &loaded(&[(crate::data::builds::CONFIG, &config)]),
        )
        .unwrap();
        assert_eq!(
            card.transform,
            ImageEvalTransformConfig::new()
                .with_size([160, 160])
                .with_interpolation(super::super::transform::ImageInterpolation::Bilinear)
                .with_crop_pct(0.95)
                .with_mean(vec![0.5; 3])
                .with_std(vec![0.5; 3])
        );
    }

    /// Label names bound without the labels they name are an
    /// `InvalidResource`.
    #[test]
    fn test_try_from_build_rejects_names_without_labels() {
        let dir = tempfile::tempdir().unwrap();
        let lemmas = dir.path().join("lemmas.txt");
        std::fs::write(&lemmas, "n1\tone\n").unwrap();
        let build = BuildRef::from(ResourceSet::given("mine", "checkpoint", &lemmas));
        ErrorMatcher::invalid_resource()
            .message_contains("binds label_names without labels")
            .assert_err(&ImageModelCard::try_from_build(
                &build,
                &loaded(&[(LABEL_NAMES, &lemmas)]),
            ));
    }
}
