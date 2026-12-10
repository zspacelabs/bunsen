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
    tensor::activation::sigmoid,
};

use crate::{
    errors::{
        BunsenError,
        BunsenResult,
        ConstraintError,
        Rule,
    },
    kits::images::support::{
        card::ImageModelCard,
        dense::ImageDensePredictor,
        transform::ImageGeometry,
    },
    ops::images::boxes::{
        decode_boxes,
        flatten_levels,
        select_boxes,
    },
};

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
}

/// The detections in a batch of model inputs.
///
/// See the [errors convention](crate::errors#convention-try_x-and-x).
///
/// # Arguments
///
/// - `model`: the detector.
/// - `card`: its card; its [`detection`](ImageModelCard::detection)'s default
///   mode says which sets are boxes and classes and how they decode and select.
/// - `images`: `[batch, channels, height, width]` model inputs.
/// - `geometry`: where each image landed in its input.
///
/// # Returns
///
/// Per image, its detections, best first.
///
/// # Errors
///
/// - [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported) for a card
///   with no detection data;
/// - [`Illegal`](crate::errors::BunsenErrorKind::Illegal) for a geometry per
///   image of another count, or labels of another class count;
/// - [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource) for a
///   model without the card's sets;
/// - the decode's and the selection's.
pub fn try_detect(
    model: &dyn ImageDensePredictor,
    card: &ImageModelCard,
    images: Tensor<4>,
    geometry: &[ImageGeometry],
) -> BunsenResult<Vec<Vec<Detection>>> {
    let detection = card
        .detection
        .as_ref()
        .ok_or_else(|| {
            BunsenError::unsupported("detecting with a card that has no detection decode")
        })?
        .default_mode();
    let batch = images.dims()[0];
    if geometry.len() != batch {
        return Err(ConstraintError::new(
            "try_detect",
            "geometry",
            Rule::Relation {
                lhs: ("geometries".into(), geometry.len().to_string()),
                op: "==",
                rhs: ("images".into(), batch.to_string()),
            },
        )
        .into());
    }
    let mut dense = model.forward_dense(images);
    let mut take = |name: &str| {
        dense
            .take(name)
            .ok_or_else(|| BunsenError::invalid_resource(format!("the model has no {name:?} maps")))
    };
    let box_maps = take(&detection.box_set)?;
    let class_maps = take(&detection.class_set)?;
    let classes = class_maps[0].dims()[1];
    if let Some(labels) = &card.labels
        && labels.len() != classes
    {
        return Err(ConstraintError::new(
            "try_detect",
            "card.labels",
            Rule::Relation {
                lhs: ("labels".into(), labels.len().to_string()),
                op: "==",
                rhs: ("classes".into(), classes.to_string()),
            },
        )
        .into());
    }
    let boxes = decode_boxes(&box_maps, &dense.strides, &detection.decode)?;
    let scores = sigmoid(flatten_levels(&class_maps));
    let selected = select_boxes(boxes, scores, &detection.selection)?;
    Ok(selected
        .into_iter()
        .zip(geometry)
        .map(|(boxes, geometry)| {
            boxes
                .into_iter()
                .map(|b| Detection {
                    xyxy: geometry.input_to_source_xyxy(b.xyxy),
                    score: b.score,
                    class: b.class,
                    label: card.labels.as_ref().map(|l| l.name(b.class).to_string()),
                })
                .collect()
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use burn::tensor::Distribution;
    use serial_test::serial;

    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        kits::images::{
            detection::driver::testing::{
                toy_detector,
                toy_detector_card,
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

        let detection = card.detection.as_ref().unwrap().default_mode();
        let mut dense = model.forward_dense(images);
        let boxes = decode_boxes(
            &dense.take("boxes").unwrap(),
            &dense.strides,
            &detection.decode,
        )
        .unwrap();
        let scores = sigmoid(flatten_levels(&dense.take("classes").unwrap()));
        let selected = select_boxes(boxes, scores, &detection.selection).unwrap();
        assert_eq!(detections.len(), 2);
        for ((got, want), g) in detections.iter().zip(selected).zip(&geometry) {
            assert!(!got.is_empty(), "random weights above 0.1 select something");
            assert_eq!(got.len(), want.len());
            for (d, w) in got.iter().zip(want) {
                assert_eq!(d.xyxy, g.input_to_source_xyxy(w.xyxy));
                assert_eq!((d.score, d.class), (w.score, w.class));
                assert_eq!(d.label.as_deref(), Some(["cat", "dog", "bus"][w.class]));
            }
        }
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
            .message_contains("no detection decode")
            .assert_err(&try_detect(
                &model,
                &toy_detector_card().with_detection(None),
                images(),
                &geometry,
            ));
        ErrorMatcher::illegal()
            .message_contains("geometries")
            .assert_err(&try_detect(&model, &toy_detector_card(), images(), &[]));
        let mut missing = toy_detector_card();
        missing
            .detection
            .as_mut()
            .unwrap()
            .default_mode_mut()
            .class_set = "masks".to_string();
        ErrorMatcher::invalid_resource()
            .message_contains("\"masks\"")
            .assert_err(&try_detect(&model, &missing, images(), &geometry));
        let two = toy_detector_card()
            .with_labels(Some(ImageLabelSet::try_parse("a\nb\n", None).unwrap()));
        ErrorMatcher::illegal()
            .message_contains("labels")
            .assert_err(&try_detect(&model, &two, images(), &geometry));
    }
}
