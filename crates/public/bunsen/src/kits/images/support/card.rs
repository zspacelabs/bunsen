//! What a pretrained image model comes with: its eval transform, labels and
//! decode.

use alloc::{
    format,
    string::{
        String,
        ToString,
    },
    vec,
    vec::Vec,
};
use core::mem::discriminant;

use burn::Tensor;

use super::{
    dense::DenseMaps,
    labels::ImageLabelSet,
    transform::ImageEvalTransformConfig,
};
#[cfg(feature = "cache")]
use crate::data::{
    builds::{
        BuildRef,
        CONFIG,
    },
    resources::LoadedResourceSet,
};
use crate::{
    errors::{
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        ConstraintError,
        Rule,
        WithOkOrPanic,
    },
    ops::images::{
        boxes::{
            BoxDecodeConfig,
            BoxSelectionConfig,
        },
        source_maps::SourceMapResize,
    },
};

/// One way a dense detector's outputs become detections: which of its
/// [`DenseMaps`] sets are its boxes and its class scores, how the boxes
/// decode, and how detections are selected. The class maps' values are
/// logits: a sigmoid makes each class's score.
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
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a name of no
    /// mode, naming the modes there are.
    pub fn try_with_default(
        mut self,
        name: &str,
    ) -> BunsenResult<Self> {
        let Some(at) = self.modes.iter().position(|m| m.name == name) else {
            return Err(ConstraintError::custom(
                "ImageDetectionCard",
                "modes",
                format!("no mode {name:?}: the modes are {:?}", self.mode_names()),
            )
            .into());
        };
        let mode = self.modes.remove(at);
        self.modes.insert(0, mode);
        Ok(self)
    }
}

/// How a semantic segmenter's outputs become class maps: which of its
/// [`DenseMaps`] sets holds its per-class logits
/// ([`try_class_map`](crate::ops::images::class_maps::try_class_map)).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageSegmentationCard {
    /// The set of the class-logit map: one, `[batch, classes, h, w]`.
    pub class_set: String,
}

/// What a depth model's map values are: their unit, and which way is near.
///
/// Each kind a depth model is trained to give is a variant; affine-invariant
/// depth (depth up to a scale and shift, near small) joins as one of its own
/// when a model gives it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepthKind {
    /// Depth in metres along the camera's axis: near small, far large.
    Metric,

    /// Relative inverse depth (disparity up to an unknown scale and shift,
    /// per image): unitless, near large, far small; 0 or less at the
    /// farthest a model sees.
    RelativeInverse,
}

impl DepthKind {
    /// The kind's name, as a tool prints it: `metric`, `relative_inverse`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Metric => "metric",
            Self::RelativeInverse => "relative_inverse",
        }
    }

    /// The kind [`name`](Self::name) names, or `None` for a name of no kind.
    pub fn from_name(name: &str) -> Option<Self> {
        [Self::Metric, Self::RelativeInverse]
            .into_iter()
            .find(|kind| kind.name() == name)
    }

    /// The values' unit: `m` for [`Metric`](Self::Metric), none for a
    /// relative kind.
    pub fn unit(self) -> Option<&'static str> {
        match self {
            Self::Metric => Some("m"),
            Self::RelativeInverse => None,
        }
    }

    /// Whether a larger value is nearer the camera: an inverse depth's.
    pub fn near_is_large(self) -> bool {
        match self {
            Self::Metric => false,
            Self::RelativeInverse => true,
        }
    }
}

/// How a depth model's outputs become depth maps: which of its
/// [`DenseMaps`] sets holds its depth, what kind of depth it is, and how its
/// reference resizes it to the source
/// ([`try_maps_to_source`](crate::ops::images::source_maps::try_maps_to_source)).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageDepthCard {
    /// The set of the depth map: one, `[batch, 1, h, w]`, of the card's
    /// [`kind`](Self::kind).
    pub depth_set: String,

    /// What the map's values are.
    pub kind: DepthKind,

    /// The resizes to the input and the source: their filter, and whether
    /// they align corners (rather than place half-pixel centres).
    pub resize: SourceMapResize,
}

impl ImageDepthCard {
    /// A card of `kind` depth in `depth_set`, resized to the source by the
    /// [`SourceMapResize`] default: bilinear, corner-aligned.
    pub fn new(
        depth_set: impl Into<String>,
        kind: DepthKind,
    ) -> Self {
        Self {
            depth_set: depth_set.into(),
            kind,
            resize: SourceMapResize::default(),
        }
    }

    /// The card resized to the source by `resize`.
    pub fn with_resize(
        self,
        resize: SourceMapResize,
    ) -> Self {
        Self { resize, ..self }
    }

    /// The card's depth map, taken out of a depth model's outputs.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Returns
    ///
    /// The map, `[batch, 1, h, w]`.
    ///
    /// # Errors
    ///
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) for
    /// outputs without the card's set, or a set of other than one map of one
    /// channel: the model is not what its card says.
    pub fn try_take_depth_map(
        &self,
        mut dense: DenseMaps,
    ) -> BunsenResult<Tensor<4>> {
        let map = dense.try_take(&self.depth_set)?.try_into_single("depth")?;
        let channels = map.dims()[1];
        if channels != 1 {
            return Err(BunsenError::malformed(format!(
                "a depth map of one channel, not {channels}"
            )));
        }
        Ok(map)
    }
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

/// One task a pretrained image model's outputs serve, and how they serve it:
/// an [`ImageModelCard`] holds one per task.
///
/// Each task bunsen decodes is a variant; keypoints and rotated boxes, when
/// it decodes them, join as variants of their own.
#[derive(Debug, Clone, PartialEq)]
pub enum ImageTaskCard {
    /// A detector's decode and selection.
    Detection(ImageDetectionCard),

    /// A semantic segmenter's class maps.
    Segmentation(ImageSegmentationCard),

    /// A depth model's depth maps.
    Depth(ImageDepthCard),
}

impl From<ImageDetectionCard> for ImageTaskCard {
    fn from(card: ImageDetectionCard) -> Self {
        Self::Detection(card)
    }
}

impl From<ImageSegmentationCard> for ImageTaskCard {
    fn from(card: ImageSegmentationCard) -> Self {
        Self::Segmentation(card)
    }
}

impl From<ImageDepthCard> for ImageTaskCard {
    fn from(card: ImageDepthCard) -> Self {
        Self::Depth(card)
    }
}

/// What a pretrained image model comes with, beside its weights: the eval
/// transform its images go through, the labels of its classes, and, per task
/// its outputs serve (a detector's, a semantic segmenter's, a depth model's),
/// how they become its predictions.
///
/// A build states the transform and the labels: its [`EVAL_TRANSFORM`]
/// argument, else its timm `config.json`'s `pretrained_cfg` (bound as
/// `config`), else the transform's defaults; its [`LABELS`] and
/// [`LABEL_NAMES`] resources, else no labels. A kit states the tasks.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageModelCard {
    /// The eval transform the model's images go through.
    pub transform: ImageEvalTransformConfig,

    /// The classes' labels, when the build binds them.
    pub labels: Option<ImageLabelSet>,

    /// The tasks the model's outputs serve, at most one of each kind; none
    /// for a classifier or an encoder.
    pub tasks: Vec<ImageTaskCard>,
}

/// The `Unsupported` error of a card with no `task` task.
fn no_task(task: &str) -> BunsenError {
    BunsenError::unsupported(format!("a card with no {task} task"))
}

impl ImageModelCard {
    /// A card with `transform`, no labels and no tasks.
    pub fn new(transform: ImageEvalTransformConfig) -> Self {
        Self {
            transform,
            labels: None,
            tasks: Vec::new(),
        }
    }

    /// The card with `task`, in place of its task of the same kind, if it has
    /// one.
    pub fn with_task(
        mut self,
        task: impl Into<ImageTaskCard>,
    ) -> Self {
        let task = task.into();
        match self
            .tasks
            .iter_mut()
            .find(|t| discriminant(*t) == discriminant(&task))
        {
            Some(slot) => *slot = task,
            None => self.tasks.push(task),
        }
        self
    }

    /// Its detection task: a detector's decode and selection.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
    /// card with no detection task.
    pub fn try_detection(&self) -> BunsenResult<&ImageDetectionCard> {
        self.tasks
            .iter()
            .find_map(|t| match t {
                ImageTaskCard::Detection(card) => Some(card),
                _ => None,
            })
            .ok_or_else(|| no_task("detection"))
    }

    /// Its detection task: a detector's decode and selection.
    ///
    /// # Panics
    /// As [`try_detection`](Self::try_detection) errs.
    pub fn detection(&self) -> &ImageDetectionCard {
        self.try_detection().ok_or_panic()
    }

    /// Its detection task, mutably: a caller choosing its mode or adjusting
    /// its selection.
    ///
    /// # Errors
    /// As [`try_detection`](Self::try_detection).
    pub fn try_detection_mut(&mut self) -> BunsenResult<&mut ImageDetectionCard> {
        self.tasks
            .iter_mut()
            .find_map(|t| match t {
                ImageTaskCard::Detection(card) => Some(card),
                _ => None,
            })
            .ok_or_else(|| no_task("detection"))
    }

    /// Its segmentation task: a semantic segmenter's class maps.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
    /// card with no segmentation task.
    pub fn try_segmentation(&self) -> BunsenResult<&ImageSegmentationCard> {
        self.tasks
            .iter()
            .find_map(|t| match t {
                ImageTaskCard::Segmentation(card) => Some(card),
                _ => None,
            })
            .ok_or_else(|| no_task("segmentation"))
    }

    /// Its segmentation task: a semantic segmenter's class maps.
    ///
    /// # Panics
    /// As [`try_segmentation`](Self::try_segmentation) errs.
    pub fn segmentation(&self) -> &ImageSegmentationCard {
        self.try_segmentation().ok_or_panic()
    }

    /// Its segmentation task, mutably.
    ///
    /// # Errors
    /// As [`try_segmentation`](Self::try_segmentation).
    pub fn try_segmentation_mut(&mut self) -> BunsenResult<&mut ImageSegmentationCard> {
        self.tasks
            .iter_mut()
            .find_map(|t| match t {
                ImageTaskCard::Segmentation(card) => Some(card),
                _ => None,
            })
            .ok_or_else(|| no_task("segmentation"))
    }

    /// Its depth task: a depth model's depth maps.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
    /// card with no depth task.
    pub fn try_depth(&self) -> BunsenResult<&ImageDepthCard> {
        self.tasks
            .iter()
            .find_map(|t| match t {
                ImageTaskCard::Depth(card) => Some(card),
                _ => None,
            })
            .ok_or_else(|| no_task("depth"))
    }

    /// Its depth task: a depth model's depth maps.
    ///
    /// # Panics
    /// As [`try_depth`](Self::try_depth) errs.
    pub fn depth(&self) -> &ImageDepthCard {
        self.try_depth().ok_or_panic()
    }

    /// Its depth task, mutably.
    ///
    /// # Errors
    /// As [`try_depth`](Self::try_depth).
    pub fn try_depth_mut(&mut self) -> BunsenResult<&mut ImageDepthCard> {
        self.tasks
            .iter_mut()
            .find_map(|t| match t {
                ImageTaskCard::Depth(card) => Some(card),
                _ => None,
            })
            .ok_or_else(|| no_task("depth"))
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
    /// [`LABELS`], [`Malformed`](crate::errors::BunsenErrorCategory::Malformed).
    #[cfg(feature = "cache")]
    pub fn try_from_build(
        model: &BuildRef,
        loaded: &LoadedResourceSet,
    ) -> BunsenResult<Self> {
        let transform = match model.stated::<ImageEvalTransformConfig>(EVAL_TRANSFORM)? {
            Some(transform) => transform,
            None => match loaded.get(CONFIG) {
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
                return Err(BunsenError::malformed(format!(
                    "{}: binds {LABEL_NAMES} without {LABELS}",
                    model.id()
                )));
            }
            None => None,
        };
        Ok(Self::new(transform).with_labels(labels))
    }

    /// Checks the card against a head of `classes` classes: its labels, when
    /// it has some, name each class.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Arguments
    /// - `owner`: who checks (a driver, a loader), naming the
    ///   [`ConstraintError`]'s owner.
    /// - `classes`: the head's class count.
    ///
    /// # Errors
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed),
    /// with a [`ConstraintError`] cause on `card.labels`, for labels of
    /// another count (a build binding the wrong `ImageNet` subset, a release
    /// file of another head).
    pub fn check_classes(
        &self,
        owner: &'static str,
        classes: usize,
    ) -> BunsenResult<()> {
        match &self.labels {
            Some(labels) if labels.len() != classes => Err(BunsenError::from_cause(
                BunsenErrorCategory::Malformed,
                ConstraintError::new(
                    owner,
                    "card.labels",
                    Rule::Relation {
                        lhs: ("labels".into(), labels.len().to_string()),
                        op: "==",
                        rhs: ("classes".into(), classes.to_string()),
                    },
                ),
            )),
            _ => Ok(()),
        }
    }

    /// The card, checked against a head of `n_classes` classes: its labels,
    /// when it has some, name each class.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    /// As [`check_classes`](Self::check_classes).
    pub fn try_for_classes(
        self,
        n_classes: usize,
    ) -> BunsenResult<Self> {
        self.check_classes("try_for_classes", n_classes)?;
        Ok(self)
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

    /// The model's card: its eval transform, its labels, and its tasks'
    /// decodes (a detector's, a segmenter's, a depth model's), if any.
    pub card: ImageModelCard,
}

#[cfg(test)]
mod depth_card_tests {
    use super::*;
    use crate::ops::images::source_maps::SourceMapFilter;

    /// Each kind's name reads back as itself; a name of no kind reads as
    /// `None`. Metric depth is in metres, near small; relative inverse
    /// depth has no unit, near large.
    #[test]
    fn test_depth_kinds() {
        for kind in [DepthKind::Metric, DepthKind::RelativeInverse] {
            assert_eq!(DepthKind::from_name(kind.name()), Some(kind));
        }
        assert_eq!(DepthKind::from_name("disparity"), None);
        assert_eq!(
            (DepthKind::Metric.unit(), DepthKind::Metric.near_is_large()),
            (Some("m"), false)
        );
        assert_eq!(
            (
                DepthKind::RelativeInverse.unit(),
                DepthKind::RelativeInverse.near_is_large()
            ),
            (None, true)
        );
    }

    /// A card resizes bilinearly with aligned corners unless it says
    /// otherwise.
    #[test]
    fn test_depth_card_resize() {
        let card = ImageDepthCard::new("depth", DepthKind::RelativeInverse);
        assert_eq!(
            (card.depth_set.as_str(), card.kind, card.resize),
            (
                "depth",
                DepthKind::RelativeInverse,
                SourceMapResize::bilinear(true)
            )
        );
        let card = card.with_resize(SourceMapResize::bicubic(false));
        assert_eq!(card.resize.filter, SourceMapFilter::Bicubic);
        assert!(!card.resize.align_corners);
    }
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
            builds::{
                BuildRef,
                CONFIG,
            },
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
            box_set: format!("{name}-boxes"),
            class_set: format!("{name}-classes"),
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
        ErrorMatcher::constraint()
            .message_contains("\"top-k\", \"suppression\", \"other\"")
            .assert_err(&card.clone().try_with_default("nms"));
        let single = ImageDetectionCard::single(mode("suppression"));
        assert_eq!(single.mode_names(), vec!["suppression"]);
        let mut empty = ImageDetectionCard { modes: vec![] };
        ErrorMatcher::constraint()
            .constraint_on("ImageDetectionCard", "modes")
            .assert_err(&empty.try_default_mode());
        ErrorMatcher::constraint()
            .constraint_on("ImageDetectionCard", "modes")
            .assert_err(&empty.try_default_mode_mut());
    }

    /// Labels must name the head's classes; a card without labels fits any
    /// head. Both checks refuse with one kind.
    #[test]
    fn test_try_for_classes() {
        let card = ImageModelCard::new(ImageEvalTransformConfig::new());
        assert!(card.clone().try_for_classes(7).is_ok());
        assert!(card.check_classes("test", 7).is_ok());
        let labelled =
            card.with_labels(Some(ImageLabelSet::try_parse("n01\nn02\n", None).unwrap()));
        assert!(labelled.clone().try_for_classes(2).is_ok());
        ErrorMatcher::malformed()
            .constraint_on("try_for_classes", "card.labels")
            .message_contains("labels (2) must be == classes (1000)")
            .assert_err(&labelled.clone().try_for_classes(1000));
        ErrorMatcher::malformed()
            .constraint_on("test", "card.labels")
            .assert_err(&labelled.check_classes("test", 3));
    }

    /// A card holds one task of each kind: another of a kind it has takes
    /// its place. Each accessor finds its kind's task, or refuses a card
    /// without one as `Unsupported`.
    #[test]
    fn test_tasks() {
        let depth = |set: &str| ImageDepthCard::new(set, DepthKind::Metric);
        let segmentation = ImageSegmentationCard {
            class_set: "classes".into(),
        };
        let mut card = ImageModelCard::new(ImageEvalTransformConfig::new())
            .with_task(depth("first"))
            .with_task(segmentation.clone())
            .with_task(depth("second"));
        assert!(matches!(
            card.tasks.as_slice(),
            [ImageTaskCard::Depth(_), ImageTaskCard::Segmentation(_)]
        ));
        assert_eq!(card.depth().depth_set, "second");
        assert_eq!(card.try_segmentation().unwrap(), &segmentation);
        card.try_depth_mut().unwrap().depth_set = "third".into();
        assert_eq!(card.try_depth().unwrap().depth_set, "third");
        card.try_segmentation_mut().unwrap().class_set = "logits".into();
        assert_eq!(card.segmentation().class_set, "logits");

        ErrorMatcher::unsupported()
            .message_contains("no detection task")
            .assert_err(&card.try_detection());
        ErrorMatcher::unsupported()
            .message_contains("no detection task")
            .assert_err(&card.try_detection_mut());
        let bare = ImageModelCard::new(ImageEvalTransformConfig::new());
        ErrorMatcher::unsupported()
            .message_contains("no depth task")
            .assert_err(&bare.try_depth());
        ErrorMatcher::unsupported()
            .message_contains("no segmentation task")
            .assert_err(&bare.try_segmentation());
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
        let card = ImageModelCard::try_from_build(&build, &loaded(&[(CONFIG, &config)])).unwrap();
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

    /// Label names bound without the labels they name are a
    /// `Malformed`.
    #[test]
    fn test_try_from_build_rejects_names_without_labels() {
        let dir = tempfile::tempdir().unwrap();
        let lemmas = dir.path().join("lemmas.txt");
        std::fs::write(&lemmas, "n1\tone\n").unwrap();
        let build = BuildRef::from(ResourceSet::given("mine", "checkpoint", &lemmas));
        ErrorMatcher::malformed()
            .message_contains("binds label_names without labels")
            .assert_err(&ImageModelCard::try_from_build(
                &build,
                &loaded(&[(LABEL_NAMES, &lemmas)]),
            ));
    }
}
