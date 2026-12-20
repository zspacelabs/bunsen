//! A dense detector's maps to detections.

use alloc::{
    format,
    string::{
        String,
        ToString,
    },
    vec::Vec,
};

use burn::{
    Tensor,
    tensor::{
        Bool,
        Int,
        TensorData,
        activation::sigmoid,
    },
};

use super::InstanceMask;
use crate::{
    errors::{
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
    },
    kits::images::support::{
        card::ImageModelCard,
        dense::ImageDensePredictor,
        transform::ImageGeometry,
    },
    ops::images::{
        boxes::{
            ScoredBox,
            flatten_levels,
            try_decode_boxes,
            try_select_boxes,
        },
        masks::assemble_masks,
    },
};

/// The detections a mask chunk assembles at once: it bounds the device's
/// `[chunk, height, width]` intermediates.
const MASK_CHUNK: usize = 32;

/// A detected object: its box in the source image, its class and score.
#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    /// Corners `x1, y1, x2, y2`, in source pixels.
    pub xyxy: [f32; 4],

    /// The class's score, in `[0, 1]`.
    pub score: f32,

    /// The class index.
    pub class: usize,

    /// The class's name, when the card has labels.
    pub label: Option<String>,

    /// Its instance mask, in the model input's pixels, for a mode with mask
    /// sets; never empty.
    pub mask: Option<InstanceMask>,
}

/// The detections in a batch of model inputs.
///
/// See the [errors convention](crate::errors#convention-try_x-and-x).
///
/// # Arguments
///
/// - `model`: the detector.
/// - `card`: its card; its [`try_detection`](ImageModelCard::try_detection)
///   task's default mode says which sets are boxes and classes, how they decode
///   and select, and which, if any, make masks.
/// - `images`: `[batch, channels, height, width]` model inputs.
/// - `geometry`: where each image landed in its input.
///
/// # Returns
///
/// Per image, its detections, best first. Under a mode with mask sets, each
/// carries its mask, and a detection whose mask is empty is dropped.
///
/// # Errors
///
/// - [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
///   card with no detection task;
/// - [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a
///   detection card of no modes, or a geometry per image of another count;
/// - [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) for a model
///   without the card's sets, a class set of no maps, labels of another class
///   count ([`ImageModelCard::check_classes`]), or mask sets that do not agree
///   (a prototype set of other than one map, or of another channel count than
///   the coefficients');
/// - the decode's and the selection's.
pub fn try_detect(
    model: &dyn ImageDensePredictor,
    card: &ImageModelCard,
    images: Tensor<4>,
    geometry: &[ImageGeometry],
) -> BunsenResult<Vec<Vec<Detection>>> {
    let detection = card.try_detection()?.try_default_mode()?;
    let [batch, _, height, width] = images.dims();
    ImageGeometry::check_batch("try_detect", geometry, batch)?;
    let mut dense = model.forward_dense(images);
    let box_set = dense.try_take(&detection.box_set)?;
    let class_maps = dense.try_take(&detection.class_set)?.maps;
    let mask_maps = match &detection.masks {
        Some(sets) => Some((
            flatten_levels(&dense.try_take(&sets.coefficients)?.maps),
            dense
                .try_take(&sets.prototypes)?
                .try_into_single("prototype")?,
        )),
        None => None,
    };
    let classes = class_maps
        .first()
        .ok_or_else(|| {
            BunsenError::malformed(format!(
                "the model's {:?} class set holds no maps",
                detection.class_set
            ))
        })?
        .dims()[1];
    card.check_classes("try_detect", classes)?;
    let boxes = try_decode_boxes(
        &box_set.maps,
        &box_set.try_integral_strides()?,
        &detection.decode,
    )?;
    let scores = sigmoid(flatten_levels(&class_maps));
    let selected = try_select_boxes(boxes, scores, &detection.selection)?;
    let masks: Vec<Vec<Option<InstanceMask>>> = match mask_maps {
        Some((coefficients, prototypes)) => selected
            .iter()
            .enumerate()
            .map(|(b, boxes)| {
                image_masks(
                    coefficients.clone().narrow(0, b, 1),
                    prototypes.clone().narrow(0, b, 1),
                    boxes,
                    [height, width],
                )
            })
            .collect::<BunsenResult<_>>()?,
        None => selected
            .iter()
            .map(|b| b.iter().map(|_| None).collect())
            .collect(),
    };
    Ok(selected
        .into_iter()
        .zip(masks)
        .zip(geometry)
        .map(|((boxes, masks), geometry)| {
            boxes
                .into_iter()
                .zip(masks)
                .filter(|(_, mask)| mask.as_ref().is_none_or(|m| !m.is_empty()))
                .map(|(b, mask)| Detection {
                    xyxy: geometry.input_to_source_xyxy(b.xyxy),
                    score: b.score,
                    class: b.class,
                    label: card.labels.as_ref().map(|l| l.name(b.class).to_string()),
                    mask,
                })
                .collect()
        })
        .collect())
}

/// One image's detections' masks, a chunk at a time: each box's point's
/// coefficients over the image's prototypes, at the input's size.
///
/// # Arguments
///
/// - `coefficients`: `[1, c, points]`, the image's flattened coefficient maps.
/// - `prototypes`: `[1, c, h_p, w_p]`.
/// - `boxes`: its selected boxes, in input pixels.
/// - `input`: the input's `[height, width]`.
fn image_masks(
    coefficients: Tensor<3>,
    prototypes: Tensor<4>,
    boxes: &[ScoredBox],
    input: [usize; 2],
) -> BunsenResult<Vec<Option<InstanceMask>>> {
    let [_, c, points] = coefficients.dims();
    let [_, pc, ph, pw] = prototypes.dims();
    if pc != c {
        return Err(BunsenError::malformed(format!(
            "{pc} prototypes for {c} mask coefficients"
        )));
    }
    let device = coefficients.device();
    let coefficients = coefficients.reshape([c, points]);
    let prototypes = prototypes.reshape([c, ph, pw]);
    let mut masks = Vec::with_capacity(boxes.len());
    for chunk in boxes.chunks(MASK_CHUNK) {
        let n = chunk.len();
        let at: Vec<i64> = chunk.iter().map(|b| b.point as i64).collect();
        let at = Tensor::<1, Int>::from_data(TensorData::new(at, [n]), &device);
        let corners: Vec<f32> = chunk.iter().flat_map(|b| b.xyxy).collect();
        let corners = Tensor::<2>::from_data(TensorData::new(corners, [n, 4]), &device);
        let dense: Tensor<3, Bool> = assemble_masks(
            coefficients.clone().select(1, at).swap_dims(0, 1),
            prototypes.clone(),
            corners,
            input,
        );
        let dense = dense
            .into_data()
            .convert::<bool>()
            .try_into_vec::<bool>()
            .or_category(BunsenErrorCategory::Invariant, "the masks")?;
        let per = input[0] * input[1];
        masks.extend(
            chunk
                .iter()
                .zip(dense.chunks(per))
                .map(|(b, d)| Some(InstanceMask::from_dense(d, input, b.xyxy))),
        );
    }
    Ok(masks)
}

#[cfg(test)]
mod tests {
    use alloc::{
        vec,
        vec::Vec,
    };

    use burn::{
        module::Param,
        tensor::Distribution,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            images::models::dense_prediction::{
                DenseBackbone,
                DenseHead,
                DensePredictionModel,
            },
            maps::MapStep2d,
        },
        errors::testing::ErrorMatcher,
        kits::images::{
            detection::driver::testing::{
                toy_detector,
                toy_detector_card,
                toy_segmenter,
                toy_segmenter_card,
            },
            support::labels::ImageLabelSet,
        },
        support::testing::{
            cpu_device,
            seeded_tensor,
        },
    };

    /// The detections are the model's maps decoded, scored by a sigmoid,
    /// selected, and mapped back to the source; named by the labels.
    #[test]
    #[serial]
    fn test_detect_is_decode_select_and_map_back() {
        let device = cpu_device();
        let (model, card) = (toy_detector(), toy_detector_card());
        let transform = &card.transform;
        let geometry = [
            transform.try_geometry([20, 30]).unwrap(),
            transform.try_geometry([30, 20]).unwrap(),
        ];
        assert_eq!(geometry[0].input, [24, 32]);
        // Both inputs are 24x32: the second as a stand-in at the first's size.
        let images = seeded_tensor::<4>(4, [2, 3, 24, 32], Distribution::Default, &device);

        let detections = try_detect(&model, &card, images.clone(), &geometry).unwrap();

        let detection = card.detection().default_mode();
        let mut dense = model.forward_dense(images);
        let box_set = dense.try_take("boxes").unwrap();
        let strides = box_set.try_integral_strides().unwrap();
        let boxes = try_decode_boxes(&box_set.maps, &strides, &detection.decode).unwrap();
        let scores = sigmoid(flatten_levels(&dense.try_take("classes").unwrap().maps));
        let selected = try_select_boxes(boxes, scores, &detection.selection).unwrap();
        assert_eq!(detections.len(), 2);
        for ((got, want), g) in detections.iter().zip(selected).zip(&geometry) {
            assert!(!got.is_empty(), "random weights above 0.1 select something");
            assert_eq!(got.len(), want.len());
            for (d, w) in got.iter().zip(want) {
                assert_eq!(d.xyxy, g.input_to_source_xyxy(w.xyxy));
                assert_eq!((d.score, d.class), (w.score, w.class));
                assert_eq!(d.label.as_deref(), Some(["cat", "dog", "bus"][w.class]));
                assert_eq!(d.mask, None, "a mode without mask sets makes no masks");
            }
        }
    }

    /// [`toy_segmenter`] with its prototype head's last conv set by `weights`
    /// (a function of the weight's shape) and its bias zeroed.
    fn with_prototype_weights(
        weights: impl FnOnce([usize; 4]) -> Tensor<4>
    ) -> DensePredictionModel {
        let mut model = toy_segmenter();
        let DenseHead::Map(head) = &mut model.heads[1] else {
            panic!("a map head");
        };
        let MapStep2d::Conv(block) = &mut head.post.as_mut().unwrap().steps[0] else {
            panic!("a conv");
        };
        block.conv.weight = Param::from_tensor(weights(block.conv.weight.dims()));
        block.conv.bias = block
            .conv
            .bias
            .take()
            .map(|b| Param::from_tensor(b.val().zeros_like()));
        model
    }

    /// Under a mode with mask sets, each detection's mask is its point's
    /// coefficients over its image's prototypes, assembled at the input's
    /// size and cut to its box; the boxes are the detector's.
    #[test]
    #[serial]
    fn test_masks_are_each_points_coefficients_over_the_prototypes() {
        let device = cpu_device();
        let (model, card) = (toy_segmenter(), toy_segmenter_card());
        let geometry = [
            card.transform.try_geometry([20, 30]).unwrap(),
            card.transform.try_geometry([24, 32]).unwrap(),
        ];
        let images = seeded_tensor::<4>(4, [2, 3, 24, 32], Distribution::Default, &device);

        let detections = try_detect(&model, &card, images.clone(), &geometry).unwrap();

        let detection = card.detection().default_mode();
        let mut dense = model.forward_dense(images);
        let box_set = dense.try_take("boxes").unwrap();
        let strides = box_set.try_integral_strides().unwrap();
        let boxes = try_decode_boxes(&box_set.maps, &strides, &detection.decode).unwrap();
        let scores = sigmoid(flatten_levels(&dense.try_take("classes").unwrap().maps));
        let coefficients = flatten_levels(&dense.try_take("mask_coefficients").unwrap().maps);
        let prototypes = dense.try_take("prototypes").unwrap();
        assert_eq!(prototypes.try_integral_strides().unwrap(), vec![[2, 2]]);
        let prototypes = prototypes.maps[0].clone();
        let selected = try_select_boxes(boxes, scores, &detection.selection).unwrap();
        let mut masked = 0;
        for (b, (got, want)) in detections.iter().zip(selected).enumerate() {
            let want: Vec<_> = want
                .into_iter()
                .map(|w| {
                    let point = Tensor::<1, Int>::from_data([w.point as i64], &device);
                    let mask = assemble_masks(
                        coefficients
                            .clone()
                            .narrow(0, b, 1)
                            .reshape([4, -1])
                            .select(1, point)
                            .swap_dims(0, 1),
                        prototypes.clone().narrow(0, b, 1).reshape([4, 12, 16]),
                        Tensor::<2>::from_data(TensorData::new(w.xyxy.to_vec(), [1, 4]), &device),
                        [24, 32],
                    )
                    .into_data()
                    .convert::<bool>()
                    .try_into_vec::<bool>()
                    .unwrap();
                    (w, InstanceMask::from_dense(&mask, [24, 32], w.xyxy))
                })
                .filter(|(_, mask)| !mask.is_empty())
                .collect();
            assert_eq!(got.len(), want.len());
            for (d, (w, mask)) in got.iter().zip(want) {
                assert_eq!((d.score, d.class), (w.score, w.class));
                assert_eq!(d.mask.as_ref(), Some(&mask));
                masked += 1;
            }
        }
        assert!(masked > 0, "random weights mask something");
    }

    /// The toys' weights are seeded: two builds are the same model.
    #[test]
    #[serial]
    fn test_toys_are_seeded() {
        let weights = |model: DensePredictionModel| {
            let DenseBackbone::ConvNet(net) = model.backbone else {
                panic!("a conv net backbone");
            };
            let MapStep2d::Conv(block) = &net.stem.steps[0] else {
                panic!("a conv");
            };
            block.conv.weight.val().into_data()
        };
        weights(toy_segmenter()).assert_eq(&weights(toy_segmenter()), true);
        weights(toy_detector()).assert_eq(&weights(toy_detector()), true);
    }

    /// A detection whose mask is empty is dropped: prototypes of all zeros
    /// make every logit 0, which no pixel passes.
    #[test]
    #[serial]
    fn test_empty_masks_are_dropped() {
        let device = cpu_device();
        let card = toy_segmenter_card();
        let model = with_prototype_weights(|shape| Tensor::zeros(shape, &cpu_device()));
        let geometry = [card.transform.try_geometry([24, 32]).unwrap()];
        let images = seeded_tensor::<4>(4, [1, 3, 24, 32], Distribution::Default, &device);

        let boxes_only = try_detect(&model, &toy_detector_card(), images.clone(), &geometry);
        assert!(
            !boxes_only.unwrap()[0].is_empty(),
            "the boxes select something"
        );
        assert!(try_detect(&model, &card, images, &geometry).unwrap()[0].is_empty());
    }

    #[test]
    #[serial]
    fn test_detect_refusals() {
        let device = cpu_device();
        let model = toy_detector();
        let geometry = [toy_detector_card()
            .transform
            .try_geometry([24, 32])
            .unwrap()];
        let images = || seeded_tensor::<4>(4, [1, 3, 24, 32], Distribution::Default, &device);

        ErrorMatcher::unsupported()
            .message_contains("no detection task")
            .assert_err(&try_detect(
                &model,
                &ImageModelCard::new(toy_detector_card().transform),
                images(),
                &geometry,
            ));
        ErrorMatcher::constraint()
            .message_contains("geometries")
            .assert_err(&try_detect(&model, &toy_detector_card(), images(), &[]));
        let mut missing = toy_detector_card();
        missing
            .try_detection_mut()
            .unwrap()
            .default_mode_mut()
            .class_set = "masks".to_string();
        ErrorMatcher::malformed()
            .message_contains("\"masks\"")
            .assert_err(&try_detect(&model, &missing, images(), &geometry));
        let two = toy_detector_card()
            .with_labels(Some(ImageLabelSet::try_parse("a\nb\n", None).unwrap()));
        ErrorMatcher::malformed()
            .constraint_on("try_detect", "card.labels")
            .assert_err(&try_detect(&model, &two, images(), &geometry));
    }
}
