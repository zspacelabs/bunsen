//! A depth model's map to depth maps.

use alloc::{
    format,
    string::ToString,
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
    ops::images::source_maps::{
        SourceFrame,
        try_maps_to_source,
    },
};

/// An image's depth map: a depth per source pixel, in metres, row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct DepthMap {
    /// The map's `[height, width]`: the source image's.
    pub size: [usize; 2],

    /// Each pixel's depth, row-major.
    pub values: Vec<f32>,
}

impl DepthMap {
    /// The depth at `(y, x)`.
    ///
    /// # Panics
    /// Outside the map.
    pub fn get(
        &self,
        y: usize,
        x: usize,
    ) -> f32 {
        let [height, width] = self.size;
        assert!(
            y < height && x < width,
            "({y}, {x}) outside {:?}",
            self.size
        );
        self.values[y * width + x]
    }

    /// The least and the greatest depth; `None` for an empty map.
    pub fn range(&self) -> Option<[f32; 2]> {
        self.values.iter().fold(None, |range, &v| {
            Some(match range {
                None => [v, v],
                Some([low, high]) => [low.min(v), high.max(v)],
            })
        })
    }

    /// The mean depth, summed in f64; `None` for an empty map.
    pub fn mean(&self) -> Option<f64> {
        (!self.values.is_empty()).then(|| {
            self.values.iter().map(|&v| f64::from(v)).sum::<f64>() / self.values.len() as f64
        })
    }
}

/// The depth maps of a batch of model inputs.
///
/// See the [errors convention](crate::errors#convention-try_x-and-x).
///
/// # Arguments
///
/// - `model`: the depth model.
/// - `card`: its card; its [`depth`](ImageModelCard::depth) names the depth set
///   and its resize.
/// - `images`: `[batch, channels, height, width]` model inputs.
/// - `geometry`: where each image landed in its input.
///
/// # Returns
///
/// Per image, its depth map at its source's size.
///
/// # Errors
///
/// - [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported) for a card
///   with no depth data, or an image its transform cropped (a depth map covers
///   the whole source);
/// - [`Illegal`](crate::errors::BunsenErrorKind::Illegal) for a geometry per
///   image of another count, or a geometry whose content leaves the input or
///   whose source is empty ([`SourceFrame::try_validate`]);
/// - [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource) for a
///   model without the card's set, or a set of other than one map of one
///   channel.
pub fn try_estimate_depth(
    model: &dyn ImageDensePredictor,
    card: &ImageModelCard,
    images: Tensor<4>,
    geometry: &[ImageGeometry],
) -> BunsenResult<Vec<DepthMap>> {
    let depth = card.depth.as_ref().ok_or_else(|| {
        BunsenError::unsupported("estimating depth with a card that has no depth data")
    })?;
    let [batch, _, height, width] = images.dims();
    if geometry.len() != batch {
        return Err(ConstraintError::new(
            "try_estimate_depth",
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
                "a depth map of an image its transform cropped (offset {:?})",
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
        .take(&depth.depth_set)
        .ok_or_else(|| {
            BunsenError::invalid_resource(format!("the model has no {:?} maps", depth.depth_set))
        })?;
    let [map]: [Tensor<4>; 1] = set.maps.try_into().map_err(|maps: Vec<_>| {
        BunsenError::invalid_resource(format!("a depth set of one map, not {}", maps.len()))
    })?;
    let [_, channels, h, w] = map.dims();
    if channels != 1 {
        return Err(BunsenError::invalid_resource(format!(
            "a depth map of one channel, not {channels}"
        )));
    }
    frames
        .iter()
        .enumerate()
        .map(|(b, frame)| {
            let values = try_maps_to_source(
                map.clone().narrow(0, b, 1).reshape([1, h, w]),
                frame,
                depth.align_corners,
            )?
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .map_err(|e| BunsenError::internal(format!("reading a depth map: {e:?}")))?;
            Ok(DepthMap {
                size: frame.size,
                values,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use serial_test::serial;

    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        kits::images::depth::driver::testing::{
            toy_depth_model,
            toy_depth_model_card,
        },
        ops::images::source_maps::maps_to_source,
        support::testing::{
            cpu_device,
            seeded_tensor,
            tensor_to_vec_as,
        },
    };

    /// Two images stretched into one 32x32 input.
    fn geometries() -> [ImageGeometry; 2] {
        [
            ImageGeometry {
                source: [20, 30],
                resized: [32, 32],
                offset: [0, 0],
                input: [32, 32],
            },
            ImageGeometry {
                source: [45, 20],
                resized: [32, 32],
                offset: [0, 0],
                input: [32, 32],
            },
        ]
    }

    /// Each image's map is its own depth through [`maps_to_source`] with its
    /// own geometry, corner-aligned as the card says, at its source's size;
    /// positive.
    #[test]
    #[serial]
    fn test_estimate_maps_each_image() {
        let device = cpu_device();
        let (model, card) = (toy_depth_model(), toy_depth_model_card());
        let images = seeded_tensor::<4>(
            8,
            [2, 3, 32, 32],
            burn::tensor::Distribution::Default,
            &device,
        );
        let geometry = geometries();
        let maps = try_estimate_depth(&model, &card, images.clone(), &geometry).unwrap();

        let depth = model.forward_dense(images).take("depth").unwrap().maps;
        let [_, _, h, w] = depth[0].dims();
        assert_eq!([h, w], [16, 16]);
        for (b, (map, g)) in maps.iter().zip(&geometry).enumerate() {
            assert_eq!(map.size, g.source);
            let frame = SourceFrame {
                input: g.input,
                content_offset: [0, 0],
                content_size: g.resized,
                size: g.source,
            };
            let want = tensor_to_vec_as::<f32, 3>(&maps_to_source(
                depth[0].clone().narrow(0, b, 1).reshape([1, h, w]),
                &frame,
                true,
            ));
            assert_eq!(map.values, want, "image {b}");
            assert!(map.values.iter().all(|&v| v > 0.0));
            let [low, high] = map.range().unwrap();
            let mean = map.mean().unwrap();
            assert!(f64::from(low) <= mean && mean <= f64::from(high));
            assert_eq!(map.get(0, 0), map.values[0]);
        }
    }

    /// No depth data, a geometry count off, a cropped image, a set the model
    /// lacks: each refused.
    #[test]
    #[serial]
    fn test_estimate_refusals() {
        let device = cpu_device();
        let (model, card) = (toy_depth_model(), toy_depth_model_card());
        let images = Tensor::<4>::zeros([2, 3, 32, 32], &device);
        let geometry = geometries();

        let bare = ImageModelCard::new(card.transform.clone());
        ErrorMatcher::unsupported()
            .message_contains("no depth data")
            .assert_err(&try_estimate_depth(
                &model,
                &bare,
                images.clone(),
                &geometry,
            ));
        ErrorMatcher::illegal().assert_err(&try_estimate_depth(
            &model,
            &card,
            images.clone(),
            &geometry[..1],
        ));
        let mut cropped = geometry.clone();
        cropped[1].offset = [-2, 0];
        ErrorMatcher::unsupported()
            .message_contains("cropped")
            .assert_err(&try_estimate_depth(&model, &card, images.clone(), &cropped));
        let mut other = card.clone();
        other.depth.as_mut().unwrap().depth_set = "classes".to_string();
        ErrorMatcher::invalid_resource()
            .message_contains("\"classes\"")
            .assert_err(&try_estimate_depth(&model, &other, images, &geometry));
    }

    /// An empty map has no range and no mean.
    #[test]
    fn test_empty_map() {
        let map = DepthMap {
            size: [0, 3],
            values: vec![],
        };
        assert_eq!((map.range(), map.mean()), (None, None));
    }
}
