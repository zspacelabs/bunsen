//! A semantic segmenter's class logits to class maps.

use alloc::{
    vec,
    vec::Vec,
};

use burn::Tensor;

use crate::{
    errors::{
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
    },
    kits::images::support::{
        card::ImageModelCard,
        dense::ImageDensePredictor,
        source_map::SourceMap,
        transform::ImageGeometry,
    },
    ops::images::class_maps::try_class_map,
};

/// An image's class map: a class index per source pixel.
///
/// A model of one class marks its pixels 1 and the rest 0; any other's
/// indices are its classes.
///
/// ## Architecture
#[doc = architecture_doc!("class_maps/summary")]
///
/// See [Class Maps][mp:class_maps] for the rest: per-pixel classification
/// and YOLO26's semantic head, why the logits are resized before the argmax,
/// the three steps back to the source image, and how a class map differs from
/// instance masks.
///
/// [mp:class_maps]: https://zspacelabs.ai/bunsen/book/modelopedia/d-classmaps.html
/// [ref:long2015fcn]: https://arxiv.org/abs/1411.4038
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassMap {
    /// The model's class count.
    pub classes: usize,

    /// Each pixel's class index, at the source image's `[height, width]`.
    pub indices: SourceMap<u32>,
}

impl ClassMap {
    /// Each index's pixel count, from 0: one per class (two for a model of
    /// one class: its 0 and 1).
    pub fn counts(&self) -> Vec<usize> {
        let mut counts = vec![0; self.classes.max(2)];
        for &i in self.indices.values() {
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
/// - `card`: its card; its
///   [`try_segmentation`](ImageModelCard::try_segmentation) task names the
///   class-logit set.
/// - `images`: `[batch, channels, height, width]` model inputs.
/// - `geometry`: where each image landed in its input.
///
/// # Returns
///
/// Per image, its class map at its source's size.
///
/// # Errors
///
/// - [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
///   card with no segmentation task, or an image its transform cropped (a class
///   map covers the whole source);
/// - [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a
///   geometry per image of another count, no classes, or a geometry whose
///   content leaves the input or whose source is empty
///   ([`SourceFrame::try_validate`](crate::ops::images::source_maps::SourceFrame::try_validate));
/// - [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) for a model
///   without the card's set, a set of other than one map, or labels of another
///   class count ([`ImageModelCard::check_classes`]).
pub fn try_segment(
    model: &dyn ImageDensePredictor,
    card: &ImageModelCard,
    images: Tensor<4>,
    geometry: &[ImageGeometry],
) -> BunsenResult<Vec<ClassMap>> {
    let segmentation = card.try_segmentation()?;
    let [batch, _, height, width] = images.dims();
    ImageGeometry::check_batch("try_segment", geometry, batch)?;
    let frames = geometry
        .iter()
        .map(|g| Ok(g.frame([height, width], g.try_uncropped_offset("class map")?)))
        .collect::<BunsenResult<Vec<_>>>()?;
    let logits = model
        .forward_dense(images)
        .try_take(&segmentation.class_set)?
        .try_into_single("class-logit")?;
    let [_, classes, h, w] = logits.dims();
    card.check_classes("try_segment", classes)?;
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
                .or_category(BunsenErrorCategory::Invariant, "reading a class map")?
                .into_iter()
                .map(|i| i as u32)
                .collect();
            Ok(ClassMap {
                classes,
                indices: SourceMap::try_new(frame.size, indices)?,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use burn::tensor::Distribution;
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
        ops::images::{
            class_maps::class_map,
            source_maps::SourceFrame,
        },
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
        let images = seeded_tensor::<4>(7, [2, 3, 32, 32], Distribution::Default, &device);
        let geometry = geometries();
        let maps = try_segment(&model, &card, images.clone(), &geometry).unwrap();

        let logits = model
            .forward_dense(images)
            .try_take("classes")
            .unwrap()
            .maps;
        let [_, classes, h, w] = logits[0].dims();
        assert_eq!(classes, 3);
        for (b, (map, g)) in maps.iter().zip(&geometry).enumerate() {
            assert_eq!(map.indices.size(), g.source);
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
            let got: Vec<i64> = map.indices.values().iter().map(|&i| i64::from(i)).collect();
            assert_eq!(got, want, "image {b}");
            assert_eq!(
                map.counts().iter().sum::<usize>(),
                g.source[0] * g.source[1]
            );
            assert_eq!(map.indices.get(0, 0), map.indices.values()[0]);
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
            .message_contains("no segmentation task")
            .assert_err(&try_segment(&model, &bare, images.clone(), &geometry));
        ErrorMatcher::constraint().assert_err(&try_segment(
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
        other.try_segmentation_mut().unwrap().class_set = "depth".to_string();
        ErrorMatcher::malformed()
            .message_contains("\"depth\"")
            .assert_err(&try_segment(&model, &other, images.clone(), &geometry));
        let two = card.with_labels(Some(ImageLabelSet::try_parse("a\nb\n", None).unwrap()));
        ErrorMatcher::malformed()
            .constraint_on("try_segment", "card.labels")
            .assert_err(&try_segment(&model, &two, images, &geometry));
    }

    /// A one-class map counts its 0s and 1s.
    #[test]
    fn test_one_class_counts_both() {
        let map = ClassMap {
            classes: 1,
            indices: SourceMap::new([1, 3], vec![1, 0, 1]),
        };
        assert_eq!(map.counts(), vec![1, 2]);
    }
}
