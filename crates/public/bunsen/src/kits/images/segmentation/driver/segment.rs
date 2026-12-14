//! A semantic segmenter's class logits to class maps.

use alloc::{
    format,
    string::ToString,
    vec,
    vec::Vec,
};

use burn::Tensor;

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
    ops::images::{
        class_maps::try_class_map,
        source_maps::SourceFrame,
    },
};

/// An image's class map: a class index per source pixel, row-major.
///
/// A model of one class marks its pixels 1 and the rest 0; any other's
/// indices are its classes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassMap {
    /// The map's `[height, width]`: the source image's.
    pub size: [usize; 2],

    /// The model's class count.
    pub classes: usize,

    /// Each pixel's class index, row-major.
    pub indices: Vec<u32>,
}

impl ClassMap {
    /// The class index at `(y, x)`.
    ///
    /// # Panics
    /// Outside the map.
    pub fn get(
        &self,
        y: usize,
        x: usize,
    ) -> u32 {
        let [height, width] = self.size;
        assert!(
            y < height && x < width,
            "({y}, {x}) outside {:?}",
            self.size
        );
        self.indices[y * width + x]
    }

    /// Each index's pixel count, from 0: one per class (two for a model of
    /// one class: its 0 and 1).
    pub fn counts(&self) -> Vec<usize> {
        let mut counts = vec![0; self.classes.max(2)];
        for &i in &self.indices {
            counts[i as usize] += 1;
        }
        counts
    }
}

/// The class maps of a batch of model inputs.
///
/// See the [errors convention](crate::errors#convention-try_x-and-x).
///
/// # Arguments
///
/// - `model`: the segmenter.
/// - `card`: its card; its [`segmentation`](ImageModelCard::segmentation) names
///   the class-logit set.
/// - `images`: `[batch, channels, height, width]` model inputs.
/// - `geometry`: where each image landed in its input.
///
/// # Returns
///
/// Per image, its class map at its source's size.
///
/// # Errors
///
/// - [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported) for a card
///   with no segmentation data, or an image its transform cropped (a class map
///   covers the whole source);
/// - [`Illegal`](crate::errors::BunsenErrorKind::Illegal) for a geometry per
///   image of another count, labels of another class count, no classes, or a
///   geometry whose content leaves the input or whose source is empty
///   ([`SourceFrame::try_validate`]);
/// - [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource) for a
///   model without the card's set, or a set of other than one map.
pub fn try_segment(
    model: &dyn ImageDensePredictor,
    card: &ImageModelCard,
    images: Tensor<4>,
    geometry: &[ImageGeometry],
) -> BunsenResult<Vec<ClassMap>> {
    let segmentation = card.segmentation.as_ref().ok_or_else(|| {
        BunsenError::unsupported("segmenting with a card that has no segmentation data")
    })?;
    let [batch, _, height, width] = images.dims();
    if geometry.len() != batch {
        return Err(ConstraintError::new(
            "try_segment",
            "geometry",
            Rule::Relation {
                lhs: ("geometries".into(), geometry.len().to_string()),
                op: "==",
                rhs: ("images".into(), batch.to_string()),
            },
        )
        .into());
    }
    let mut frames = Vec::with_capacity(batch);
    for g in geometry {
        let [y, x] = g.offset;
        if y < 0 || x < 0 {
            return Err(BunsenError::unsupported(format!(
                "a class map of an image its transform cropped (offset {:?})",
                g.offset
            )));
        }
        frames.push(SourceFrame {
            input: [height, width],
            content_offset: [y as usize, x as usize],
            content_size: g.resized,
            size: g.source,
        });
    }
    let set = model
        .forward_dense(images)
        .take(&segmentation.class_set)
        .ok_or_else(|| {
            BunsenError::invalid_resource(format!(
                "the model has no {:?} maps",
                segmentation.class_set
            ))
        })?;
    let [logits]: [Tensor<4>; 1] = set.maps.try_into().map_err(|maps: Vec<_>| {
        BunsenError::invalid_resource(format!("a class-logit set of one map, not {}", maps.len()))
    })?;
    let [_, classes, h, w] = logits.dims();
    if let Some(labels) = &card.labels
        && labels.len() != classes
    {
        return Err(ConstraintError::new(
            "try_segment",
            "card.labels",
            Rule::Relation {
                lhs: ("labels".into(), labels.len().to_string()),
                op: "==",
                rhs: ("classes".into(), classes.to_string()),
            },
        )
        .into());
    }
    frames
        .iter()
        .enumerate()
        .map(|(b, frame)| {
            let map = try_class_map(
                logits.clone().narrow(0, b, 1).reshape([classes, h, w]),
                frame,
            )?;
            let indices = map
                .into_data()
                .convert::<i64>()
                .try_into_vec::<i64>()
                .map_err(|e| BunsenError::internal(format!("reading a class map: {e:?}")))?
                .into_iter()
                .map(|i| i as u32)
                .collect();
            Ok(ClassMap {
                size: frame.size,
                classes,
                indices,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use serial_test::serial;

    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        kits::images::{
            segmentation::driver::testing::{
                toy_class_segmenter,
                toy_class_segmenter_card,
            },
            support::labels::ImageLabelSet,
        },
        ops::images::class_maps::class_map,
        support::testing::{
            cpu_device,
            int_tensor_to_vec,
            seeded_tensor,
        },
    };

    /// Two images in one 32x32 input, each its own letterbox.
    fn geometries() -> [ImageGeometry; 2] {
        [
            ImageGeometry {
                source: [20, 30],
                resized: [21, 32],
                offset: [5, 0],
                input: [32, 32],
            },
            ImageGeometry {
                source: [45, 20],
                resized: [32, 14],
                offset: [0, 9],
                input: [32, 32],
            },
        ]
    }

    /// Each image's map is its own logits' [`class_map`] through its own
    /// geometry, at its source's size, its indices the model's classes.
    #[test]
    #[serial]
    fn test_segment_maps_each_image() {
        let device = cpu_device();
        let (model, card) = (toy_class_segmenter(), toy_class_segmenter_card());
        let images = seeded_tensor::<4>(
            7,
            [2, 3, 32, 32],
            burn::tensor::Distribution::Default,
            &device,
        );
        let geometry = geometries();
        let maps = try_segment(&model, &card, images.clone(), &geometry).unwrap();

        let logits = model.forward_dense(images).take("classes").unwrap().maps;
        let [_, classes, h, w] = logits[0].dims();
        assert_eq!(classes, 3);
        for (b, (map, g)) in maps.iter().zip(&geometry).enumerate() {
            assert_eq!(map.size, g.source);
            assert_eq!(map.classes, 3);
            let frame = SourceFrame {
                input: g.input,
                content_offset: g.offset.map(|v| v as usize),
                content_size: g.resized,
                size: g.source,
            };
            let want = int_tensor_to_vec(&class_map(
                logits[0].clone().narrow(0, b, 1).reshape([classes, h, w]),
                &frame,
            ));
            let got: Vec<i64> = map.indices.iter().map(|&i| i64::from(i)).collect();
            assert_eq!(got, want, "image {b}");
            assert_eq!(
                map.counts().iter().sum::<usize>(),
                g.source[0] * g.source[1]
            );
            assert_eq!(map.get(0, 0), map.indices[0]);
        }
    }

    /// No segmentation data, a geometry count off, a cropped image, a set
    /// the model lacks, or labels of another count: each refused.
    #[test]
    #[serial]
    fn test_segment_refusals() {
        let device = cpu_device();
        let (model, card) = (toy_class_segmenter(), toy_class_segmenter_card());
        let images = Tensor::<4>::zeros([2, 3, 32, 32], &device);
        let geometry = geometries();

        let bare = ImageModelCard::new(card.transform.clone());
        ErrorMatcher::unsupported()
            .message_contains("no segmentation data")
            .assert_err(&try_segment(&model, &bare, images.clone(), &geometry));
        ErrorMatcher::illegal().assert_err(&try_segment(
            &model,
            &card,
            images.clone(),
            &geometry[..1],
        ));
        let mut cropped = geometry;
        cropped[1].offset = [-2, 0];
        ErrorMatcher::unsupported()
            .message_contains("cropped")
            .assert_err(&try_segment(&model, &card, images.clone(), &cropped));
        let mut other = card.clone();
        other.segmentation.as_mut().unwrap().class_set = "depth".to_string();
        ErrorMatcher::invalid_resource()
            .message_contains("\"depth\"")
            .assert_err(&try_segment(&model, &other, images.clone(), &geometry));
        let two = card.with_labels(Some(ImageLabelSet::try_parse("a\nb\n", None).unwrap()));
        ErrorMatcher::illegal().assert_err(&try_segment(&model, &two, images, &geometry));
    }

    /// A one-class map counts its 0s and 1s.
    #[test]
    fn test_one_class_counts_both() {
        let map = ClassMap {
            size: [1, 3],
            classes: 1,
            indices: vec![1, 0, 1],
        };
        assert_eq!(map.counts(), vec![1, 2]);
    }
}
