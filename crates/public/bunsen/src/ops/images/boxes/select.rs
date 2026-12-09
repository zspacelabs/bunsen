//! Detection selection on the device: confidence, suppression, a cap.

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
        Int,
    },
};

use crate::errors::{
    BunsenError,
    BunsenResult,
    ConstraintError,
};

/// How a dense detector's decoded boxes are selected: suppression.
#[derive(Config, Debug, PartialEq)]
pub struct BoxSelectionConfig {
    /// A point is a candidate when its best class score is above this.
    #[config(default = 0.25)]
    pub confidence: f64,

    /// A box suppresses a lower-scored box of its class whose `IoU` with it is
    /// above this.
    #[config(default = 0.5)]
    pub overlap: f64,

    /// At most this many detections per image, best first.
    #[config(default = 1000)]
    pub max_detections: usize,

    /// The candidates per image: the points with the best scores, before the
    /// confidence threshold. Suppression compares every pair of them, so it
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
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal), with a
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
/// [`Illegal`](crate::errors::BunsenErrorKind::Illegal) for an invalid
/// config, or boxes and scores of other batches or points.
pub fn select_boxes(
    boxes: Tensor<3>,
    scores: Tensor<3>,
    config: &BoxSelectionConfig,
) -> BunsenResult<Vec<Vec<ScoredBox>>> {
    config.try_validate()?;
    let [batch, four, points] = boxes.dims();
    let [score_batch, _, score_points] = scores.dims();
    if four != 4 || score_batch != batch || score_points != points {
        return Err(ConstraintError::custom(
            "select_boxes",
            "scores",
            format!(
                "boxes {:?} and scores {:?} must be [batch, 4, points] and [batch, classes, points]",
                boxes.dims(),
                scores.dims()
            ),
        )
        .into());
    }
    let device = boxes.device();
    let boxes = boxes.cast(DType::F32);
    let scores = scores.cast(DType::F32);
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
    let corners = boxes
        .swap_dims(1, 2)
        .gather(1, index.reshape([batch, k, 1]).expand([batch, k, 4]));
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
        let settled = next.clone().equal(kept.clone()).all().into_scalar::<bool>();
        kept = next;
        if settled {
            break;
        }
    }

    // 4: read back, and keep the first `max_detections` per image.
    let read = |t: Tensor<2>| -> BunsenResult<Vec<f32>> {
        t.into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .map_err(|e| BunsenError::internal(format!("the selection: {e:?}")))
    };
    let kept = read(kept.float())?;
    let score = read(score)?;
    let class = read(class.float())?;
    let corners = read(corners.reshape([batch, 4 * k]))?;
    Ok((0..batch)
        .map(|b| {
            (0..k)
                .filter(|&i| kept[b * k + i] > 0.5)
                .take(config.max_detections)
                .map(|i| {
                    let c = &corners[(b * k + i) * 4..(b * k + i + 1) * 4];
                    ScoredBox {
                        xyxy: [c[0], c[1], c[2], c[3]],
                        score: score[b * k + i],
                        class: class[b * k + i] as usize,
                    }
                })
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
    use crate::support::testing::{
        cpu_device,
        seeded_tensor,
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
        let iou = pairwise_iou(b.swap_dims(1, 2));
        let iou = iou
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .unwrap();
        let expected = [1.0, 1.0 / 7.0, 0.0, 1.0 / 7.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        for (a, e) in iou.iter().zip(expected) {
            assert!((a - e).abs() < 1e-6, "{iou:?}");
        }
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
        let out = select_boxes(b, s, &BoxSelectionConfig::new().with_overlap(0.3)).unwrap();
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
        let out = select_boxes(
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
        let xy = xy
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .unwrap();
        let wh = wh
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .unwrap();
        let corners: Vec<[f32; 4]> = (0..n)
            .map(|i| {
                let (x, y, w, h) = (xy[2 * i], xy[2 * i + 1], wh[2 * i], wh[2 * i + 1]);
                [x, y, x + w, y + h]
            })
            .collect();
        let s = seeded_tensor::<2>(9, [3, n], Distribution::Uniform(0.0, 1.0), &device);
        let s = s
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .unwrap();
        let rows: Vec<Vec<f32>> = s.chunks(n).map(<[f32]>::to_vec).collect();

        for config in [
            BoxSelectionConfig::new(),
            BoxSelectionConfig::new()
                .with_overlap(0.2)
                .with_confidence(0.1),
            BoxSelectionConfig::new().with_max_detections(5),
        ] {
            let expected = host_greedy(&corners, &rows, &config);
            let out = select_boxes(boxes(&corners), scores(&rows), &config).unwrap();
            let got: Vec<(usize, usize)> = out[0]
                .iter()
                .map(|d| {
                    let p = corners.iter().position(|c| *c == d.xyxy).unwrap();
                    (p, d.class)
                })
                .collect();
            assert_eq!(got, expected, "{config:?}");
            assert!(expected.len() > 3, "the clutter selects several boxes");
        }
    }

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
                select_boxes(b.clone(), s.clone(), &config).is_err(),
                "{config:?}"
            );
        }
        let two = scores(&[vec![0.5, 0.4]]);
        assert!(select_boxes(b, two, &BoxSelectionConfig::new()).is_err());
    }
}
