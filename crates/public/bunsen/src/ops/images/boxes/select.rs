//! Detection selection on the device: suppression or top-k.

use alloc::{
    format,
    vec::Vec,
};

use burn::{
    Tensor,
    config::Config,
    tensor::{
        Bool,
        DType,
        Element,
        Int,
        kind::Basic,
    },
};

use crate::errors::{
    BunsenErrorCategory,
    BunsenResult,
    ConstraintError,
    ForeignResultExt,
};

/// How a selection picks its detections among the candidates.
#[derive(Config, Debug, Copy, PartialEq, Eq)]
pub enum BoxSelectionMode {
    /// Each point its best class; per-class suppression by overlap among the
    /// points above the confidence threshold. A detector trained with a
    /// one-to-many assignment (several points per object) needs it.
    Suppression,

    /// The best (point, class) pairs, as many as `max_detections` or the
    /// points, whichever is fewer, best first, those above the confidence
    /// threshold kept; no suppression, and a point may appear under several
    /// classes. For a detector trained with a one-to-one
    /// assignment (one point per object).
    TopK,
}

/// How a dense detector's decoded boxes are selected: suppression, or
/// top-k ([`BoxSelectionMode`]).
#[derive(Config, Debug, PartialEq)]
pub struct BoxSelectionConfig {
    /// The selection.
    #[config(default = "BoxSelectionMode::Suppression")]
    pub mode: BoxSelectionMode,

    /// A detection is kept when its score is above this.
    #[config(default = 0.25)]
    pub confidence: f64,

    /// Under suppression, a box suppresses a lower-scored box of its class
    /// whose `IoU` with it is above this.
    #[config(default = 0.5)]
    pub overlap: f64,

    /// At most this many detections per image, best first.
    #[config(default = 1000)]
    pub max_detections: usize,

    /// Under suppression, the candidates per image: the points with the best
    /// scores, before the confidence threshold. Suppression compares every
    /// pair of them, so it
    /// costs `candidates²` per image; the selection is exact whenever no
    /// more points than this pass the threshold.
    #[config(default = 1024)]
    pub candidates: usize,
}

impl BoxSelectionConfig {
    /// Validates the config: the thresholds in `[0, 1]`, a nonzero cap and
    /// candidate count.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause.
    pub fn try_validate(&self) -> BunsenResult<()> {
        for (field, value) in [("confidence", self.confidence), ("overlap", self.overlap)] {
            if !(0.0..=1.0).contains(&value) {
                return Err(ConstraintError::out_of_range(
                    "BoxSelectionConfig",
                    field,
                    value,
                    "[0, 1]",
                )
                .into());
            }
        }
        if self.max_detections == 0 {
            return Err(
                ConstraintError::zero_or_empty("BoxSelectionConfig", "max_detections").into(),
            );
        }
        if self.candidates == 0 {
            return Err(ConstraintError::zero_or_empty("BoxSelectionConfig", "candidates").into());
        }
        Ok(())
    }
}

/// A selected box: its corners, its score and its class.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoredBox {
    /// `x1, y1, x2, y2`, in the boxes' pixels.
    pub xyxy: [f32; 4],

    /// The class's score.
    pub score: f32,

    /// The class.
    pub class: usize,

    /// The point it was predicted at: its index into the flattened levels
    /// ([`flatten_levels`](super::flatten_levels)), where a further set's
    /// prediction for it (its mask coefficients) is read.
    pub point: usize,
}

/// Every pair's intersection over union.
///
/// # Arguments
///
/// - `boxes`: `[batch, n, 4]` corners `x1, y1, x2, y2`.
///
/// # Returns
///
/// `[batch, n, n]`: entry `(i, j)` is boxes `i` and `j`'s `IoU`. Two boxes of
/// no area have a `NaN` `IoU`, which no threshold passes.
pub fn pairwise_iou(boxes: Tensor<3>) -> Tensor<3> {
    let [batch, n, _] = boxes.dims();
    let side = |k: usize| boxes.clone().narrow(2, k, 1);
    let (x1, y1, x2, y2) = (side(0), side(1), side(2), side(3));
    let rows = |t: Tensor<3>| t.expand([batch, n, n]);
    let cols = |t: Tensor<3>| t.swap_dims(1, 2).expand([batch, n, n]);
    let w = (rows(x2.clone()).min_pair(cols(x2.clone()))
        - rows(x1.clone()).max_pair(cols(x1.clone())))
    .clamp_min(0.0);
    let h = (rows(y2.clone()).min_pair(cols(y2.clone()))
        - rows(y1.clone()).max_pair(cols(y1.clone())))
    .clamp_min(0.0);
    let inter = w * h;
    let area = (x2 - x1) * (y2 - y1);
    let union = rows(area.clone()) + cols(area) - inter.clone();
    inter / union
}

/// Selects detections from a dense detector's decoded boxes and class
/// scores, on the device; only the selection is read back.
///
/// Under [`TopK`](BoxSelectionMode::TopK), the `k` best (point, class) pairs
/// over every point and class, `k` the fewer of `max_detections` and the
/// points (as the reference's head counts), best first, those above
/// `confidence` kept. Computed in two steps, the same selection, ties aside:
/// the `k` points of the best best-class score, then the `k` best pairs among
/// them (a pair outside those points cannot outrank `k` pairs inside them).
///
/// Under [`Suppression`](BoxSelectionMode::Suppression):
///
/// 1. Each point's score is its best class's, and its class that class.
/// 2. The `candidates` best points per image are taken (fewer when there are
///    fewer points), best first; those above `confidence` are candidates.
/// 3. Suppression within each class, greedy by score: a candidate is kept
///    unless a kept, better candidate of its class overlaps it by more than
///    `overlap` (`IoU`). Greedy suppression is sequential; here it is the fixed
///    point of applying that rule to every candidate at once, from all
///    candidates kept. The rule fixes the best candidate's decision in the
///    first round and each next one's a round later, so the fixed point is the
///    greedy result, usually reached in a few rounds; each round reads back one
///    value.
/// 4. The first `max_detections` kept, best first.
///
/// # Arguments
///
/// - `boxes`: `[batch, 4, points]` corners `x1, y1, x2, y2`.
/// - `scores`: `[batch, classes, points]` class scores (probabilities).
///
/// # Returns
///
/// Per image, its detections, best first.
///
/// # Errors
///
/// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for an invalid
/// config, boxes and scores of other batches or points, no points or no
/// classes.
pub fn try_select_boxes(
    boxes: Tensor<3>,
    scores: Tensor<3>,
    config: &BoxSelectionConfig,
) -> BunsenResult<Vec<Vec<ScoredBox>>> {
    config.try_validate()?;
    let [batch, four, points] = boxes.dims();
    let [score_batch, classes, score_points] = scores.dims();
    if four != 4 || score_batch != batch || score_points != points {
        return Err(ConstraintError::custom(
            "try_select_boxes",
            "scores",
            format!(
                "boxes {:?} and scores {:?} must be [batch, 4, points] and [batch, classes, points]",
                boxes.dims(),
                scores.dims()
            ),
        )
        .into());
    }
    if points == 0 || classes == 0 {
        return Err(ConstraintError::zero_or_empty("try_select_boxes", "scores").into());
    }
    let device = boxes.device();
    let boxes = boxes.cast(DType::F32);
    let scores = scores.cast(DType::F32);
    if config.mode == BoxSelectionMode::TopK {
        return select_top_k(boxes, scores, config);
    }
    let k = config.candidates.min(points);

    // 1-2: each point's best class, then the `k` best points.
    let (best, class) = scores.max_dim_with_indices(1);
    let (best, class) = (
        best.reshape([batch, points]),
        class.reshape([batch, points]),
    );
    // A full sort, cut to `k`: burn's top-k builds a kernel per `k` and shape,
    // and at a `k` of a thousand that build does not finish on CUDA.
    let (score, index): (Tensor<2>, Tensor<2, Int>) = best.sort_descending_with_indices(1);
    let (score, index) = (score.narrow(1, 0, k), index.narrow(1, 0, k));
    let class = class.gather(1, index.clone());
    let corners = boxes.swap_dims(1, 2).gather(
        1,
        index.clone().reshape([batch, k, 1]).expand([batch, k, 4]),
    );
    let candidate: Tensor<2, Bool> = score.clone().greater_elem(config.confidence);

    // 3: `suppresses[b, i, j]`: candidate `i`, better than `j`, of `j`'s
    // class, overlaps it by more than the threshold.
    let order = Tensor::<1, Int>::arange(0..k as i64, &device);
    let better = order
        .clone()
        .reshape([1, k, 1])
        .expand([batch, k, k])
        .lower(order.reshape([1, 1, k]).expand([batch, k, k]));
    let same_class = class
        .clone()
        .reshape([batch, k, 1])
        .expand([batch, k, k])
        .equal(class.clone().reshape([batch, 1, k]).expand([batch, k, k]));
    let suppresses = pairwise_iou(corners.clone())
        .greater_elem(config.overlap)
        .bool_and(better)
        .bool_and(same_class)
        .float();
    let mut kept = candidate.clone();
    // Round `r` fixes the `r`th candidate's decision: `k` rounds suffice.
    for _ in 0..=k {
        let hit = kept
            .clone()
            .float()
            .reshape([batch, 1, k])
            .matmul(suppresses.clone())
            .reshape([batch, k])
            .greater_elem(0.0);
        let next = candidate.clone().bool_and(hit.bool_not());
        let settled = next
            .clone()
            .equal(kept.clone())
            .all()
            .try_into_scalar::<bool>()
            .or_category(
                BunsenErrorCategory::Invariant,
                "reading the suppression back",
            )?;
        kept = next;
        if settled {
            break;
        }
    }

    // 4: read back, and keep the first `max_detections` per image.
    let kept: Vec<f32> = read_vec(kept.float())?;
    let rows = read_scored(score, class, index, corners)?;
    Ok(rows
        .into_iter()
        .zip(kept.chunks(k))
        .map(|(row, kept)| {
            row.into_iter()
                .zip(kept)
                .filter(|&(_, &kept)| kept > 0.5)
                .map(|(scored, _)| scored)
                .take(config.max_detections)
                .collect()
        })
        .collect())
}

/// Each image's `k` candidates, read back in order: `score`, `class` and
/// `point` `[batch, k]`, `corners` `[batch, k, 4]`.
fn read_scored(
    score: Tensor<2>,
    class: Tensor<2, Int>,
    point: Tensor<2, Int>,
    corners: Tensor<3>,
) -> BunsenResult<Vec<Vec<ScoredBox>>> {
    let [batch, k] = score.dims();
    let score: Vec<f32> = read_vec(score)?;
    let class: Vec<i64> = read_vec(class)?;
    let point: Vec<i64> = read_vec(point)?;
    let corners: Vec<f32> = read_vec(corners)?;
    Ok((0..batch)
        .map(|b| {
            (b * k..(b + 1) * k)
                .map(|i| {
                    let c = &corners[i * 4..(i + 1) * 4];
                    ScoredBox {
                        xyxy: [c[0], c[1], c[2], c[3]],
                        score: score[i],
                        class: class[i] as usize,
                        point: point[i] as usize,
                    }
                })
                .collect()
        })
        .collect())
}

/// A tensor's values, read back as `E`.
fn read_vec<E: Element, const D: usize, K: Basic>(tensor: Tensor<D, K>) -> BunsenResult<Vec<E>> {
    tensor
        .try_into_vec_as::<E>()
        .or_category(BunsenErrorCategory::Invariant, "reading the selection back")
}

/// [`try_select_boxes`] under [`TopK`](BoxSelectionMode::TopK), on f32 boxes and
/// scores.
fn select_top_k(
    boxes: Tensor<3>,
    scores: Tensor<3>,
    config: &BoxSelectionConfig,
) -> BunsenResult<Vec<Vec<ScoredBox>>> {
    let [batch, classes, points] = scores.dims();
    let k = config.max_detections.min(points);
    // The `k` points of the best best-class score: a full sort, cut to `k`
    // (burn's top-k does not finish building at a `k` of a thousand on CUDA).
    let (best, _) = scores.clone().max_dim_with_indices(1);
    let (_, index): (Tensor<2>, Tensor<2, Int>) = best
        .reshape([batch, points])
        .sort_descending_with_indices(1);
    let index = index.narrow(1, 0, k);
    // Their `k · classes` pairs, point-major; the `k` best.
    let pairs = scores
        .gather(
            2,
            index
                .clone()
                .reshape([batch, 1, k])
                .expand([batch, classes, k]),
        )
        .swap_dims(1, 2)
        .reshape([batch, k * classes]);
    let (score, pair): (Tensor<2>, Tensor<2, Int>) = pairs.sort_descending_with_indices(1);
    let (score, pair) = (score.narrow(1, 0, k), pair.narrow(1, 0, k));
    let class = pair.clone().remainder_scalar(classes as i64);
    let point = index.gather(1, pair.div_scalar(classes as i64));
    let corners = boxes.swap_dims(1, 2).gather(
        1,
        point.clone().reshape([batch, k, 1]).expand([batch, k, 4]),
    );

    let confidence = config.confidence as f32;
    Ok(read_scored(score, class, point, corners)?
        .into_iter()
        .map(|row| {
            row.into_iter()
                .take_while(|scored| scored.score > confidence)
                .collect()
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use burn::tensor::{
        Distribution,
        TensorData,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        support::testing::{
            assert_close_to_vec,
            cpu_device,
            seeded_tensor,
            tensor_to_vec_as,
        },
    };

    fn boxes(rows: &[[f32; 4]]) -> Tensor<3> {
        let n = rows.len();
        let data: Vec<f32> = (0..4)
            .flat_map(|c| rows.iter().map(move |r| r[c]))
            .collect();
        Tensor::<3>::from_data(TensorData::new(data, [1, 4, n]), &cpu_device())
    }

    fn scores(rows: &[Vec<f32>]) -> Tensor<3> {
        let (classes, n) = (rows.len(), rows[0].len());
        let data: Vec<f32> = rows.iter().flatten().copied().collect();
        Tensor::<3>::from_data(TensorData::new(data, [1, classes, n]), &cpu_device())
    }

    #[test]
    fn test_pairwise_iou() {
        let b = boxes(&[
            [0.0, 0.0, 2.0, 2.0],
            [1.0, 1.0, 3.0, 3.0],
            [5.0, 5.0, 6.0, 6.0],
        ]);
        let iou = tensor_to_vec_as::<f32, _>(&pairwise_iou(b.swap_dims(1, 2)));
        let expected = [1.0, 1.0 / 7.0, 0.0, 1.0 / 7.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        assert_close_to_vec(&iou, &expected, 1e-6);
    }

    /// A chain: box 0 suppresses box 1, which would have suppressed box 2;
    /// greedy suppression keeps box 2, since box 1 is gone. Box 3, another
    /// class, overlaps box 0 and stays; box 4 is under the threshold.
    #[test]
    #[serial]
    fn test_greedy_chain() {
        let b = boxes(&[
            [0.0, 0.0, 10.0, 10.0],
            [4.0, 0.0, 14.0, 10.0],
            [9.0, 0.0, 19.0, 10.0],
            [0.0, 0.0, 10.0, 10.0],
            [50.0, 50.0, 60.0, 60.0],
        ]);
        let s = scores(&[vec![0.9, 0.8, 0.7, 0.0, 0.2], vec![0.0, 0.0, 0.0, 0.6, 0.0]]);
        // `IoU`(0, 1) = 60 / 140 and `IoU`(1, 2) = 50 / 150 = 0.33; `IoU`(0, 2)
        // = 10 / 190.
        let out = try_select_boxes(b, s, &BoxSelectionConfig::new().with_overlap(0.3)).unwrap();
        let picked: Vec<(usize, usize)> = out[0]
            .iter()
            .map(|d| ((d.xyxy[0] as usize), d.class))
            .collect();
        assert_eq!(picked, vec![(0, 0), (9, 0), (0, 1)]);
        assert_eq!(out[0][0].score, 0.9);
    }

    /// The cap keeps the best; fewer points than candidates is fine.
    #[test]
    #[serial]
    fn test_cap_and_few_points() {
        let b = boxes(&[
            [0.0, 0.0, 1.0, 1.0],
            [10.0, 0.0, 11.0, 1.0],
            [20.0, 0.0, 21.0, 1.0],
        ]);
        let s = scores(&[vec![0.5, 0.9, 0.7]]);
        let out = try_select_boxes(
            b,
            s,
            &BoxSelectionConfig::new()
                .with_max_detections(2)
                .with_candidates(64),
        )
        .unwrap();
        let scores: Vec<f32> = out[0].iter().map(|d| d.score).collect();
        assert_eq!(scores, vec![0.9, 0.7]);
    }

    /// Greedy suppression on the host, as the reference runs it: candidates
    /// above the threshold, best first; each kept unless a kept box of its
    /// class overlaps it by more than the threshold.
    fn host_greedy(
        corners: &[[f32; 4]],
        scores: &[Vec<f32>],
        config: &BoxSelectionConfig,
    ) -> Vec<(usize, usize)> {
        let iou = |a: [f32; 4], b: [f32; 4]| {
            let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
            let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
            let inter = w * h;
            inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
        };
        let mut order: Vec<(usize, usize, f32)> = (0..corners.len())
            .map(|p| {
                let (c, s) = scores
                    .iter()
                    .enumerate()
                    .map(|(c, row)| (c, row[p]))
                    .fold((0, f32::MIN), |a, b| if b.1 > a.1 { b } else { a });
                (p, c, s)
            })
            .filter(|&(_, _, s)| f64::from(s) > config.confidence)
            .collect();
        order.sort_by(|a, b| b.2.total_cmp(&a.2));
        let mut kept: Vec<(usize, usize)> = Vec::new();
        for (p, c, _) in order {
            if kept
                .iter()
                .all(|&(q, d)| d != c || f64::from(iou(corners[q], corners[p])) <= config.overlap)
            {
                kept.push((p, c));
            }
        }
        kept.truncate(config.max_detections);
        kept
    }

    /// On seeded clutter (200 boxes in a small field, 3 classes), the device
    /// selection is the host's greedy suppression, detection for detection.
    #[test]
    #[serial]
    fn test_matches_host_greedy() {
        let device = cpu_device();
        let n = 200;
        let xy = seeded_tensor::<2>(7, [n, 2], Distribution::Uniform(0.0, 40.0), &device);
        let wh = seeded_tensor::<2>(8, [n, 2], Distribution::Uniform(4.0, 16.0), &device);
        let xy = tensor_to_vec_as::<f32, _>(&xy);
        let wh = tensor_to_vec_as::<f32, _>(&wh);
        let corners: Vec<[f32; 4]> = (0..n)
            .map(|i| {
                let (x, y, w, h) = (xy[2 * i], xy[2 * i + 1], wh[2 * i], wh[2 * i + 1]);
                [x, y, x + w, y + h]
            })
            .collect();
        let s = seeded_tensor::<2>(9, [3, n], Distribution::Uniform(0.0, 1.0), &device);
        let s = tensor_to_vec_as::<f32, _>(&s);
        let rows: Vec<Vec<f32>> = s.chunks(n).map(<[f32]>::to_vec).collect();

        for config in [
            BoxSelectionConfig::new(),
            BoxSelectionConfig::new()
                .with_overlap(0.2)
                .with_confidence(0.1),
            BoxSelectionConfig::new().with_max_detections(5),
        ] {
            let expected = host_greedy(&corners, &rows, &config);
            let out = try_select_boxes(boxes(&corners), scores(&rows), &config).unwrap();
            let got: Vec<(usize, usize)> = out[0]
                .iter()
                .map(|d| {
                    assert_eq!(corners[d.point], d.xyxy, "a box is its point's");
                    (d.point, d.class)
                })
                .collect();
            assert_eq!(got, expected, "{config:?}");
            assert!(expected.len() > 3, "the clutter selects several boxes");
        }
    }

    /// Top-k: no suppression (two overlapping boxes of a class both kept), a
    /// point under each class it scores in the best pairs, best first, as many
    /// pairs as the points (3) or `max_detections`, whichever is fewer.
    #[test]
    #[serial]
    fn test_top_k_by_hand() {
        let corners = [
            [0.0, 0.0, 10.0, 10.0],
            [1.0, 1.0, 11.0, 11.0],
            [50.0, 50.0, 60.0, 60.0],
        ];
        let rows = vec![vec![0.9, 0.8, 0.1], vec![0.7, 0.2, 0.3]];
        let config = BoxSelectionConfig::new().with_mode(BoxSelectionMode::TopK);
        let got: Vec<(usize, usize, f32)> =
            try_select_boxes(boxes(&corners), scores(&rows), &config).unwrap()[0]
                .iter()
                .map(|d| {
                    assert_eq!(corners[d.point], d.xyxy, "a box is its point's");
                    (d.point, d.class, d.score)
                })
                .collect();
        assert_eq!(got, vec![(0, 0, 0.9), (1, 0, 0.8), (0, 1, 0.7)]);
        let capped = try_select_boxes(
            boxes(&corners),
            scores(&rows),
            &config.clone().with_max_detections(2),
        )
        .unwrap();
        assert_eq!(capped[0].len(), 2);
        assert_eq!(capped[0][1].score, 0.8);
    }

    /// On seeded scores (200 points, 7 classes), top-k is the host's top-k
    /// over every (point, class) pair, cut and thresholded, pair for pair.
    #[test]
    #[serial]
    fn test_top_k_matches_host() {
        let device = cpu_device();
        let n = 200;
        let corners: Vec<[f32; 4]> = (0..n)
            .map(|i| {
                let x = i as f32;
                [x, 0.0, x + 4.0, 4.0]
            })
            .collect();
        let s = tensor_to_vec_as::<f32, _>(&seeded_tensor::<2>(
            11,
            [7, n],
            Distribution::Uniform(0.0, 1.0),
            &device,
        ));
        let rows: Vec<Vec<f32>> = s.chunks(n).map(<[f32]>::to_vec).collect();
        for (k, confidence) in [(1000, 0.25), (30, 0.25), (50, 0.9)] {
            let config = BoxSelectionConfig::new()
                .with_mode(BoxSelectionMode::TopK)
                .with_max_detections(k)
                .with_confidence(confidence);
            let mut pairs: Vec<(f32, usize, usize)> = (0..n)
                .flat_map(|p| (0..7).map(move |c| (p, c)))
                .map(|(p, c)| (rows[c][p], p, c))
                .collect();
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
            let expected: Vec<(usize, usize)> = pairs
                .iter()
                .take(k.min(n))
                .filter(|(score, _, _)| *score > confidence as f32)
                .map(|&(_, p, c)| (p, c))
                .collect();
            let got: Vec<(usize, usize)> =
                try_select_boxes(boxes(&corners), scores(&rows), &config).unwrap()[0]
                    .iter()
                    .map(|d| {
                        assert_eq!(corners[d.point], d.xyxy, "a box is its point's");
                        (d.point, d.class)
                    })
                    .collect();
            assert_eq!(got, expected, "k {k}, confidence {confidence}");
            assert!(!expected.is_empty());
        }
    }

    /// Invalid configs, boxes and scores that disagree, and no points or no
    /// classes are refused.
    #[test]
    fn test_refusals() {
        let b = boxes(&[[0.0, 0.0, 1.0, 1.0]]);
        let s = scores(&[vec![0.5]]);
        for config in [
            BoxSelectionConfig::new().with_confidence(1.5),
            BoxSelectionConfig::new().with_overlap(-0.1),
            BoxSelectionConfig::new().with_max_detections(0),
            BoxSelectionConfig::new().with_candidates(0),
        ] {
            assert!(
                try_select_boxes(b.clone(), s.clone(), &config).is_err(),
                "{config:?}"
            );
        }
        let two = scores(&[vec![0.5, 0.4]]);
        ErrorMatcher::constraint()
            .constraint_on("try_select_boxes", "scores")
            .assert_err(&try_select_boxes(b, two, &BoxSelectionConfig::new()));
        let device = cpu_device();
        for mode in [BoxSelectionMode::Suppression, BoxSelectionMode::TopK] {
            let config = BoxSelectionConfig::new().with_mode(mode);
            ErrorMatcher::constraint()
                .constraint_on("try_select_boxes", "scores")
                .message_contains("must not be zero or empty")
                .assert_err(&try_select_boxes(
                    Tensor::<3>::zeros([1, 4, 2], &device),
                    Tensor::<3>::zeros([1, 0, 2], &device),
                    &config,
                ));
            ErrorMatcher::constraint()
                .constraint_on("try_select_boxes", "scores")
                .message_contains("must not be zero or empty")
                .assert_err(&try_select_boxes(
                    Tensor::<3>::zeros([1, 4, 0], &device),
                    Tensor::<3>::zeros([1, 2, 0], &device),
                    &config,
                ));
        }
    }
}
