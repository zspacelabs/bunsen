//! The checks every detection test shares: a photo's maps, decode and
//! detections against its fixture, the card against the release file's
//! facts, and the tolerances.

use bunsen::{
    blocks::images::models::dense_prediction::DensePredictionModel,
    kits::images::{
        detection::driver::{
            InstanceMask,
            try_detect,
        },
        support::{
            card::ImageModelCard,
            dense::ImageDensePredictor,
            transform::ImageGeometry,
        },
    },
    ops::images::boxes::{
        flatten_levels,
        try_decode_boxes,
        try_select_boxes,
    },
    support::testing::{
        NamedBound,
        NamedTolerance,
        TestBackend,
        ToleranceMeasurement,
        ToleranceReportEntry,
        tensor_to_vec_as,
    },
};
use burn::{
    Tensor,
    tensor::{
        DType,
        Device,
        Int,
        TensorData,
        activation::sigmoid,
    },
};
use validation_support::photos::{
    PreprocessBounds,
    compare,
    input_key,
};

use crate::{
    PhotoFixture,
    ReferenceMask,
    RowFixture,
};

/// When a detection of bunsen's is the reference's: the same class, the
/// score within `score`, and the box within `corner` source pixels on every
/// corner or, under `min_iou`, overlapping it at least that much. A
/// [`Tolerances`]' matching bounds on one backend ([`Tolerances::matching`]).
///
/// The overlap allows a near tie: where two points of one object score
/// within the precision's error, either may win the suppression, and their
/// boxes differ by a few pixels.
#[derive(Debug, Clone, Copy)]
pub struct DetectionTolerance {
    /// The largest corner difference, in source pixels.
    pub corner: f32,
    /// The smallest `IoU` that matches whatever the corners, if any.
    pub min_iou: Option<f32>,
    /// The largest score difference. A detection of either side left
    /// unmatched must score within this of the confidence threshold: the
    /// threshold may cut it on one side.
    pub score: f32,
}

/// The tolerances of one precision.
#[derive(Debug, Clone, Copy)]
pub struct Tolerances {
    /// A raw channel's mean or mean absolute value over every point:
    /// `|bunsen - reference| <= absolute + relative * |reference|`
    /// ([`compare`]), as are `corner` and `score`.
    pub raw_mean: NamedTolerance,
    /// A decoded corner, in input pixels, at a best point.
    pub corner: NamedTolerance,
    /// A class score at a best point.
    pub score: NamedTolerance,
    /// A selected detection's largest corner difference from the
    /// reference's match, in source pixels ([`DetectionTolerance::corner`]).
    pub detection_corner: NamedBound,
    /// A selected detection's largest score difference from the reference's
    /// match ([`DetectionTolerance::score`]).
    pub detection_score: NamedBound,
    /// How far a selected detection's box `IoU` with the reference's may fall
    /// short of 1 for the two to match whatever their corners: `1 -
    /// min_iou` ([`DetectionTolerance::min_iou`]); none when only the
    /// corners match.
    pub detection_iou_shortfall: Option<NamedBound>,
    /// How far the `IoU` of a matched detection's mask with the reference's
    /// may fall short of 1: `1 - IoU`.
    pub mask_iou_shortfall: NamedBound,
}

impl Tolerances {
    /// The matching bounds on `device`'s backend, in f32.
    pub fn matching(
        &self,
        device: &Device,
    ) -> DetectionTolerance {
        DetectionTolerance {
            corner: self.detection_corner.on(device) as f32,
            min_iou: self
                .detection_iou_shortfall
                .map(|shortfall| 1.0 - shortfall.on(device) as f32),
            score: self.detection_score.on(device) as f32,
        }
    }

    /// Appends a mode's matched worst to the tolerance report, when one is
    /// asked for, under the matching bounds: the largest corner difference of
    /// the pairs matched by their corners, the largest score difference, and
    /// the `IoU` shortfall of the pairs matched by their overlap alone. It
    /// checks nothing: the matching holds them.
    #[track_caller]
    pub fn report_matched(
        &self,
        matched: &MatchedWorst,
        device: &Device,
    ) {
        if !ToleranceReportEntry::is_asked_for() {
            return;
        }
        let mut bounds = vec![
            (self.detection_corner, matched.corner_matched as f64),
            (self.detection_score, matched.score as f64),
        ];
        if let Some(shortfall) = self.detection_iou_shortfall {
            bounds.push((shortfall, 1.0 - matched.iou_matched as f64));
        }
        for (bound, measured) in bounds {
            ToleranceReportEntry::new(
                device,
                Some(bound.name),
                ToleranceMeasurement::Bound {
                    bound: bound.on(device),
                    measured,
                },
            )
            .append();
        }
    }
}

/// float32, on wgpu (and every backend but CUDA), with CUDA's values as
/// overrides: CUDA's TF32 matmuls round to a 10-bit mantissa, and the
/// `YOLO11` and `YOLO26` rows' attention runs through them (the `YOLOv8`
/// rows, all convs, measure as on wgpu).
///
/// Measured on the rows (2026-12-09, card 1): at most 1.7e-5 on a raw
/// channel's mean, 2.2e-3 input pixels on a decoded corner (a point scoring
/// under 0.01), 1.7e-4 on a class score (`yolo11x`'s goldfish, a point no
/// selection keeps, scoring 0.35; the reference's own float32 is 6e-5 from its
/// float64 there; every other row within 3e-5); 3.9e-4 source pixels on a
/// selected detection's corner (`yolo26m`) and 1.2e-5 on its score
/// (`yolo26l`'s person, 0.534), every detection the reference's. The
/// segmenters' masks: at least 0.999992 `IoU` (`yolo26l-seg`), a few pixels
/// of a mask. Each bound is about three or four times the largest.
///
/// On CUDA (2026-12-09, card 1): at most 2.6e-4 on a raw channel's mean
/// (`yolo26n`), 0.26 input pixels on a decoded corner (`yolo26m`), 2.9e-3 on
/// a class score (`yolo11x`); 0.05 source pixels on a selected detection's
/// corner (`yolo26n`) and 9.5e-4 on its score (`yolo26l`), every detection
/// the reference's; masks at least 0.99976 `IoU` (`yolo26l-seg`). Each bound
/// is about three times the largest.
pub const F32: Tolerances = Tolerances {
    raw_mean: NamedTolerance::new("detection raw mean", 0.0, 5e-5).on_backend(
        TestBackend::Cuda,
        0.0,
        1e-3,
    ),
    corner: NamedTolerance::new("detection decoded corner", 0.0, 1e-2).on_backend(
        TestBackend::Cuda,
        0.0,
        0.75,
    ),
    score: NamedTolerance::new("detection class score", 0.0, 5e-4).on_backend(
        TestBackend::Cuda,
        0.0,
        1e-2,
    ),
    detection_corner: NamedBound::new("detection matched corner", 1e-3_f32 as f64)
        .on_backend(TestBackend::Cuda, 0.15_f32 as f64),
    detection_score: NamedBound::new("detection matched score", 5e-5_f32 as f64)
        .on_backend(TestBackend::Cuda, 3e-3_f32 as f64),
    detection_iou_shortfall: None,
    mask_iou_shortfall: NamedBound::new("detection mask IoU shortfall", 1.0 - 0.99997)
        .on_backend(TestBackend::Cuda, 1.0 - 0.999),
};

/// How far bunsen's own preprocessing may be from the reference's input:
/// the mean over every value, and the largest, in `[0, 1]` units. The two
/// decode the JPEG with different libraries (`image` and `OpenCV`'s `libjpeg`)
/// and resize in different arithmetic (float and `OpenCV`'s fixed point).
/// The bounds are the f32 `5e-3` and `0.025`, widened, as the gap is f32.
///
/// Measured on the photos (2026-12-09): 1.5e-3 on average on the worst
/// photo, 0.0157 (4 levels of 255) at most; every input the reference's
/// size. The bounds are about three times the mean and six levels.
pub const PREPROCESS: PreprocessBounds = PreprocessBounds {
    mean: NamedBound::new("detection preprocess mean", 5e-3_f32 as f64),
    max: NamedBound::new("detection preprocess max", 0.025_f32 as f64),
};

/// The worst differences of one photo's checks.
#[derive(Debug, Clone, Copy)]
pub struct Worst {
    /// Raw channel means and mean absolute values.
    pub raw_mean: f32,
    /// Decoded corners at the best points.
    pub corner: f32,
    /// Class scores at the best points.
    pub score: f32,
    /// A matched detection's corner.
    pub detection_corner: f32,
    /// A matched detection's score.
    pub detection_score: f32,
    /// A matched detection's `IoU` with the reference's: the smallest.
    pub detection_iou: f32,
    /// A matched detection's mask's `IoU` with the reference's: the smallest.
    pub mask_iou: f64,
}

impl Default for Worst {
    fn default() -> Self {
        Self {
            raw_mean: 0.0,
            corner: 0.0,
            score: 0.0,
            detection_corner: 0.0,
            detection_score: 0.0,
            detection_iou: 1.0,
            mask_iou: 1.0,
        }
    }
}

impl Worst {
    /// The larger of each.
    pub fn max(
        self,
        other: Self,
    ) -> Self {
        Self {
            raw_mean: self.raw_mean.max(other.raw_mean),
            corner: self.corner.max(other.corner),
            score: self.score.max(other.score),
            detection_corner: self.detection_corner.max(other.detection_corner),
            detection_score: self.detection_score.max(other.detection_score),
            detection_iou: self.detection_iou.min(other.detection_iou),
            mask_iou: self.mask_iou.min(other.mask_iou),
        }
    }
}

/// The `IoU` of two `x1, y1, x2, y2` boxes.
pub fn iou(
    a: &[f32],
    b: &[f32],
) -> f32 {
    let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = w * h;
    let area = |x: &[f32]| (x[2] - x[0]) * (x[3] - x[1]);
    inter / (area(a) + area(b) - inter)
}

/// The worst of the matched pairs of [`match_detections`].
#[derive(Debug, Default, Clone, Copy)]
pub struct MatchedWorst {
    /// The largest corner difference, in source pixels.
    pub corner: f32,
    /// The largest score difference.
    pub score: f32,
    /// The smallest `IoU`.
    pub iou: f32,
    /// The largest corner difference of the pairs within the corner bound.
    pub corner_matched: f32,
    /// The smallest `IoU` of the pairs matched by their overlap alone (their
    /// corners past the bound); `1` when there are none.
    pub iou_matched: f32,
}

/// Matches bunsen's detections to the reference's, as sets: each reference
/// detection to an unmatched one of bunsen's within `tolerance`, the
/// nearest by its corners. Detections are `x1, y1, x2, y2, score, class`.
///
/// # Panics
/// When a detection is unmatched away from the confidence threshold `conf`.
pub fn match_detections(
    what: &str,
    ours: &[[f32; 6]],
    reference: &[[f32; 6]],
    tolerance: &DetectionTolerance,
    conf: f32,
) -> MatchedWorst {
    match_detection_pairs(what, ours, reference, tolerance, conf).0
}

/// [`match_detections`], with the matched pairs: `(reference, ours)`
/// indices.
///
/// # Panics
/// As [`match_detections`].
pub fn match_detection_pairs(
    what: &str,
    ours: &[[f32; 6]],
    reference: &[[f32; 6]],
    tolerance: &DetectionTolerance,
    conf: f32,
) -> (MatchedWorst, Vec<(usize, usize)>) {
    let mut pairs = Vec::new();
    let mut taken = vec![false; ours.len()];
    let mut worst = MatchedWorst {
        iou: 1.0,
        iou_matched: 1.0,
        ..Default::default()
    };
    for (at, r) in reference.iter().enumerate() {
        let found = ours
            .iter()
            .enumerate()
            .filter(|(i, o)| !taken[*i] && o[5] == r[5])
            .map(|(i, o)| {
                let corner = (0..4).map(|k| (o[k] - r[k]).abs()).fold(0f32, f32::max);
                (i, corner, (o[4] - r[4]).abs(), iou(&o[..4], &r[..4]))
            })
            .filter(|(_, corner, score, iou)| {
                *score <= tolerance.score
                    && (*corner <= tolerance.corner
                        || tolerance.min_iou.is_some_and(|min| *iou >= min))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1));
        match found {
            Some((i, corner, score, iou)) => {
                taken[i] = true;
                pairs.push((at, i));
                worst.corner = worst.corner.max(corner);
                worst.score = worst.score.max(score);
                worst.iou = worst.iou.min(iou);
                if corner <= tolerance.corner {
                    worst.corner_matched = worst.corner_matched.max(corner);
                } else {
                    worst.iou_matched = worst.iou_matched.min(iou);
                }
            }
            None => assert!(
                (r[4] - conf).abs() <= tolerance.score,
                "{what}: the reference's {r:?} has no match in {ours:?}"
            ),
        }
    }
    for (o, taken) in ours.iter().zip(&taken) {
        assert!(
            *taken || (o[4] - conf).abs() <= tolerance.score,
            "{what}: bunsen's {o:?} has no match in {reference:?}"
        );
    }
    (worst, pairs)
}

/// The `IoU` of bunsen's mask and the reference's, over the window holding
/// both.
pub fn mask_iou(
    ours: &InstanceMask,
    reference: &ReferenceMask,
) -> f64 {
    let ([oy, ox], [oh, ow]) = (ours.origin, ours.span.size());
    let ([ry, rx], [rh, rw]) = (reference.origin, reference.size);
    let window = [
        oy.min(ry),
        ox.min(rx),
        (oy + oh).max(ry + rh),
        (ox + ow).max(rx + rw),
    ];
    reference.iou_with(|y, x| ours.get(y, x), window)
}

/// A mode's detections through the detection driver, `card`'s default mode
/// on `input`: each as `x1, y1, x2, y2, score, class` in source pixels, and
/// its mask.
pub fn driver_detections(
    model: &dyn ImageDensePredictor,
    card: &ImageModelCard,
    input: Tensor<4>,
    geometry: &ImageGeometry,
) -> (Vec<[f32; 6]>, Vec<InstanceMask>) {
    let [detections] = try_detect(model, card, input, core::slice::from_ref(geometry))
        .expect("detect")
        .try_into()
        .expect("one image");
    detections
        .into_iter()
        .map(|d| {
            let [x1, y1, x2, y2] = d.xyxy;
            (
                [x1, y1, x2, y2, d.score, d.class as f32],
                d.mask.expect("a segmenter's detection has a mask"),
            )
        })
        .unzip()
}

/// A segmenter's mode on one photo: its detections through the driver
/// against the reference's, and each matched one's mask; the worst match and
/// the smallest mask `IoU`.
///
/// # Panics
/// When a detection is unmatched (as [`match_detections`]), or a matched
/// mask's `IoU` falls short of 1 by more than `tol.mask_iou_shortfall`.
#[allow(clippy::too_many_arguments)]
fn check_segmenter_mode(
    what: &str,
    model: &dyn ImageDensePredictor,
    card: &ImageModelCard,
    input: Tensor<4>,
    geometry: &ImageGeometry,
    reference: &[[f32; 6]],
    masks: &[ReferenceMask],
    tol: &Tolerances,
) -> (MatchedWorst, f64, usize) {
    let mode = card.detection().default_mode();
    let device = input.device();
    let (ours, our_masks) = driver_detections(model, card, input, geometry);
    let (matched, pairs) = match_detection_pairs(
        what,
        &ours,
        reference,
        &tol.matching(&device),
        mode.selection.confidence as f32,
    );
    tol.report_matched(&matched, &device);
    let mut worst = 1f64;
    for (r, o) in pairs {
        let iou = mask_iou(&our_masks[o], &masks[r]);
        tol.mask_iou_shortfall.assert_holds(
            &format!(
                "{what}: detection {r}'s mask (class {}), {iou:.4} IoU with the reference's",
                reference[r][5]
            ),
            1.0 - iou,
            &device,
        );
        worst = worst.min(iou);
    }
    (matched, worst, ours.len())
}

/// One photo through `model`: its raw means, decoded best points and
/// detections against `photo`'s, on the reference's `input`.
#[allow(clippy::too_many_arguments)]
pub fn check_photo(
    what: &str,
    model: &dyn ImageDensePredictor,
    card: &ImageModelCard,
    fixture: &RowFixture,
    photo: &PhotoFixture,
    input: Tensor<4>,
    tol: &Tolerances,
) -> Worst {
    let detection = card.detection().default_mode();
    let device = input.device();
    let matching = tol.matching(&device);
    let segmenter = photo.masks.is_some();
    let driver_input = segmenter.then(|| input.clone());
    let mut dense = model.forward_dense(input);
    let box_set = dense.take(&detection.box_set).expect("the box maps");
    let (box_maps, box_strides) = (box_set.maps, box_set.strides);
    let class_maps = dense
        .take(&detection.class_set)
        .expect("the class maps")
        .maps;

    // The raw maps: each channel's mean and mean absolute value.
    let raw = Tensor::cat(
        vec![
            flatten_levels(&box_maps).cast(DType::F32),
            flatten_levels(&class_maps).cast(DType::F32),
        ],
        1,
    );
    let means = compare(
        &tensor_to_vec_as::<f32, _>(&raw.clone().mean_dim(2)),
        &photo.raw_mean,
        &tol.raw_mean,
        &device,
    );
    let magnitudes = compare(
        &tensor_to_vec_as::<f32, _>(&raw.abs().mean_dim(2)),
        &photo.raw_mean_abs,
        &tol.raw_mean,
        &device,
    );
    let raw_map_worst = means.worst.max(magnitudes.worst);
    assert_eq!(
        means.misses + magnitudes.misses,
        0,
        "{what}: raw channel means out (max {raw_map_worst:.3e})",
    );

    // A segmenter's mask coefficients (the mode's copy) and prototypes, as
    // the raw maps.
    let mut raw_worst = raw_map_worst;
    if let Some(stats) = &photo.mask_stats {
        let sets = detection
            .masks
            .as_ref()
            .expect("a segmenter's mode has mask sets");
        let coefficients = flatten_levels(
            &dense
                .take(&sets.coefficients)
                .expect("the coefficient maps")
                .maps,
        )
        .cast(DType::F32);
        let prototypes = dense.set(&sets.prototypes).expect("the prototypes").maps[0]
            .clone()
            .cast(DType::F32)
            .flatten::<3>(2, 3);
        for (name, actual, expected) in [
            (
                "coefficient means",
                tensor_to_vec_as::<f32, _>(&coefficients.clone().mean_dim(2)),
                &stats.coefficient_mean,
            ),
            (
                "coefficient mean magnitudes",
                tensor_to_vec_as::<f32, _>(&coefficients.abs().mean_dim(2)),
                &stats.coefficient_mean_abs,
            ),
            (
                "prototype means",
                tensor_to_vec_as::<f32, _>(&prototypes.clone().mean_dim(2)),
                &stats.prototype_mean,
            ),
            (
                "prototype mean magnitudes",
                tensor_to_vec_as::<f32, _>(&prototypes.abs().mean_dim(2)),
                &stats.prototype_mean_abs,
            ),
        ] {
            let c = compare(&actual, expected, &tol.raw_mean, &device);
            assert_eq!(c.misses, 0, "{what}: {name} out (max {:.3e})", c.worst);
            raw_worst = raw_worst.max(c.worst);
        }
    }

    // The decode, at the reference's best points.
    let boxes = try_decode_boxes(&box_maps, &box_strides, &detection.decode).expect("decode");
    let scores = sigmoid(flatten_levels(&class_maps).cast(DType::F32));
    let index = Tensor::<1, Int>::from_data(
        TensorData::new(
            photo
                .top_index
                .iter()
                .map(|&i| i as i64)
                .collect::<Vec<_>>(),
            [photo.top_index.len()],
        ),
        &device,
    );
    let decoded = Tensor::cat(
        vec![
            boxes.clone().select(2, index.clone()),
            scores.clone().select(2, index),
        ],
        1,
    )
    .squeeze_dim::<2>(0)
    .transpose();
    let decoded = tensor_to_vec_as::<f32, _>(&decoded);
    let classes = fixture.classes();
    let (corners, ref_corners): (Vec<f32>, Vec<f32>) = decoded
        .chunks_exact(4 + classes)
        .zip(photo.top_decoded.chunks_exact(4 + classes))
        .flat_map(|(a, e)| a[..4].iter().copied().zip(e[..4].iter().copied()))
        .unzip();
    let (class_scores, ref_scores): (Vec<f32>, Vec<f32>) = decoded
        .chunks_exact(4 + classes)
        .zip(photo.top_decoded.chunks_exact(4 + classes))
        .flat_map(|(a, e)| a[4..].iter().copied().zip(e[4..].iter().copied()))
        .unzip();
    let c = compare(&corners, &ref_corners, &tol.corner, &device);
    let (corner, m) = (c.worst, c.misses);
    assert_eq!(m, 0, "{what}: {m} decoded corners out (max {corner:.3e})");
    let c = compare(&class_scores, &ref_scores, &tol.score, &device);
    let (score, m) = (c.worst, c.misses);
    assert_eq!(m, 0, "{what}: {m} class scores out (max {score:.3e})");

    // The selection, back in the photo's pixels.
    let geometry = card
        .transform
        .try_geometry(photo.header.source_hw)
        .expect("the geometry");
    assert_eq!(
        geometry.input, photo.header.input_hw,
        "{what}: the input size"
    );
    // A segmenter's detections come through the driver, each with its mask,
    // a detection of an empty mask dropped as the reference drops it.
    if let (Some(input), Some(masks)) = (driver_input, &photo.masks) {
        let (matched, iou, n) = check_segmenter_mode(
            what,
            model,
            card,
            input.clone(),
            &geometry,
            &photo.detections,
            masks,
            tol,
        );
        let mut suppression = card.clone();
        let detection = suppression.try_detection_mut().expect("a detection card");
        *detection = detection
            .clone()
            .try_with_default("suppression")
            .expect("a suppression mode");
        let (other, other_iou, other_n) = check_segmenter_mode(
            &format!("{what} (suppression)"),
            model,
            &suppression,
            input,
            &geometry,
            photo
                .suppression
                .as_deref()
                .expect("the suppressed detections"),
            photo.suppression_masks.as_deref().expect("their masks"),
            tol,
        );
        println!(
            "{what}: {n} detections ({} reference), suppression {other_n} ({}); raw \
             {raw_worst:.2e}, corner {corner:.2e}, score {score:.2e}, detection corner {:.2e} \
             score {:.2e} IoU {:.4}, mask IoU {:.4}",
            photo.detections.len(),
            photo.suppression.as_ref().map_or(0, Vec::len),
            matched.corner.max(other.corner),
            matched.score.max(other.score),
            matched.iou.min(other.iou),
            iou.min(other_iou),
        );
        return Worst {
            raw_mean: raw_worst,
            corner,
            score,
            detection_corner: matched.corner.max(other.corner),
            detection_score: matched.score.max(other.score),
            detection_iou: matched.iou.min(other.iou),
            mask_iou: iou.min(other_iou),
        };
    }

    let [selected] = try_select_boxes(boxes, scores, &detection.selection)
        .expect("select")
        .try_into()
        .expect("one image");
    assert!(
        selected.windows(2).all(|p| p[0].score >= p[1].score),
        "{what}: best first"
    );
    let ours: Vec<[f32; 6]> = selected
        .iter()
        .map(|b| {
            let [x1, y1, x2, y2] = geometry.input_to_source_xyxy(b.xyxy);
            [x1, y1, x2, y2, b.score, b.class as f32]
        })
        .collect();
    let matched = match_detections(
        what,
        &ours,
        &photo.detections,
        &matching,
        detection.selection.confidence as f32,
    );
    tol.report_matched(&matched, &device);
    println!(
        "{what}: {} detections ({} reference); raw {:.2e}, corner {corner:.2e}, score \
         {score:.2e}, detection corner {:.2e} score {:.2e} IoU {:.4}",
        ours.len(),
        photo.detections.len(),
        raw_map_worst,
        matched.corner,
        matched.score,
        matched.iou,
    );

    // A two-mode detector's other mode, suppression on its first copy.
    let matched = match &photo.suppression {
        None => matched,
        Some(reference) => {
            let mode = card
                .detection()
                .modes
                .iter()
                .find(|m| m.name == "suppression")
                .expect("a suppression mode");
            let box_set = dense.take(&mode.box_set).expect("the box maps");
            let boxes =
                try_decode_boxes(&box_set.maps, &box_set.strides, &mode.decode).expect("decode");
            let scores = sigmoid(
                flatten_levels(&dense.take(&mode.class_set).expect("the class maps").maps)
                    .cast(DType::F32),
            );
            let [selected] = try_select_boxes(boxes, scores, &mode.selection)
                .expect("select")
                .try_into()
                .expect("one image");
            let ours: Vec<[f32; 6]> = selected
                .iter()
                .map(|b| {
                    let [x1, y1, x2, y2] = geometry.input_to_source_xyxy(b.xyxy);
                    [x1, y1, x2, y2, b.score, b.class as f32]
                })
                .collect();
            let other = match_detections(
                &format!("{what} (suppression)"),
                &ours,
                reference,
                &matching,
                mode.selection.confidence as f32,
            );
            tol.report_matched(&other, &device);
            println!(
                "{what} (suppression): {} detections ({} reference); detection corner {:.2e} \
                 score {:.2e} IoU {:.4}",
                ours.len(),
                reference.len(),
                other.corner,
                other.score,
                other.iou,
            );
            MatchedWorst {
                corner: matched.corner.max(other.corner),
                score: matched.score.max(other.score),
                iou: matched.iou.min(other.iou),
                corner_matched: matched.corner_matched.max(other.corner_matched),
                iou_matched: matched.iou_matched.min(other.iou_matched),
            }
        }
    };
    Worst {
        raw_mean: raw_map_worst,
        corner,
        score,
        detection_corner: matched.corner,
        detection_score: matched.score,
        detection_iou: matched.iou,
        mask_iou: 1.0,
    }
}

/// The card's facts against the release file's, as the fixture records them.
pub fn check_card(
    row: &str,
    model: &DensePredictionModel,
    card: &ImageModelCard,
    fixture: &RowFixture,
) {
    let labels = card.labels.as_ref().expect("labels");
    let names: Vec<&str> = (0..labels.len()).map(|i| labels.name(i)).collect();
    assert_eq!(names, fixture.names, "{row}: the class names");
    assert_eq!(
        card.detection().mode_names(),
        fixture.modes,
        "{row}: the detection modes"
    );
    let detection = card.detection().default_mode();
    assert_eq!(
        detection.decode.distances.channels(),
        4 * fixture.bins,
        "{row}: bins"
    );
    let selection = &detection.selection;
    let args = &fixture.predictor;
    assert!(!args.agnostic_nms, "{row}: suppression per class");
    assert_eq!(
        (
            selection.confidence,
            selection.overlap,
            selection.max_detections
        ),
        (args.conf, args.iou, args.max_det),
        "{row}: the selection is the predictor's"
    );
    let strides: Vec<usize> = model
        .dense_set_strides(&detection.box_set)
        .expect("the box set's strides")
        .iter()
        .map(|[h, w]| {
            assert_eq!(h, w, "{row}: square strides");
            *h
        })
        .collect();
    assert_eq!(strides, fixture.strides, "{row}: strides");
    assert_eq!(
        input_key(&card.transform),
        fixture.input_key,
        "{row}: the card's transform is the fixture's"
    );
}
