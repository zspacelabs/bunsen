//! A depth model's map to depth maps.

use alloc::{
    format,
    vec::Vec,
};

use burn::Tensor;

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
        source_map::SourceMap,
        transform::ImageGeometry,
    },
    ops::images::source_maps::try_maps_to_source,
};

/// An image's depth map: a depth per source pixel, of its model card's
/// [`DepthKind`](crate::kits::images::support::card::DepthKind) (metres, or
/// a relative inverse depth, near large), row-major, at the source image's
/// `[height, width]`; [`range`](SourceMap::range) and
/// [`mean`](SourceMap::mean) summarise it.
pub type DepthMap = SourceMap<f32>;

/// The depth maps of a batch of model inputs.
///
/// See the [errors convention](crate::errors#convention-try_x-and-x).
///
/// # Arguments
///
/// - `model`: the depth model.
/// - `card`: its card; its [`try_depth`](ImageModelCard::try_depth) task names
///   the depth set, its kind and its resize.
/// - `images`: `[batch, channels, height, width]` model inputs.
/// - `geometry`: where each image landed in its input.
///
/// # Returns
///
/// Per image, its depth map at its source's size.
///
/// # Errors
///
/// - [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
///   card with no depth task, or an image its transform cropped (a depth map
///   covers the whole source);
/// - [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a
///   geometry per image of another count, or a geometry whose content leaves
///   the input or whose source is empty
///   ([`SourceFrame::try_validate`](crate::ops::images::source_maps::SourceFrame::try_validate));
/// - [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) for a model
///   without the card's set, or a set of other than one map of one channel.
pub fn try_estimate_depth(
    model: &dyn ImageDensePredictor,
    card: &ImageModelCard,
    images: Tensor<4>,
    geometry: &[ImageGeometry],
) -> BunsenResult<Vec<DepthMap>> {
    let depth = card.try_depth()?;
    let [batch, _, height, width] = images.dims();
    ImageGeometry::check_batch("try_estimate_depth", geometry, batch)?;
    let frames = geometry
        .iter()
        .map(|g| Ok(g.frame([height, width], g.try_uncropped_offset("depth map")?)))
        .collect::<BunsenResult<Vec<_>>>()?;
    let map = model
        .forward_dense(images)
        .try_take(&depth.depth_set)?
        .try_into_single("depth")?;
    let [_, channels, h, w] = map.dims();
    if channels != 1 {
        return Err(BunsenError::malformed(format!(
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
                depth.resize,
            )?
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .or_category(BunsenErrorCategory::Invariant, "reading a depth map")?;
            DepthMap::try_new(frame.size, values)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use burn::tensor::Distribution;
    use serial_test::serial;

    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        kits::images::depth::driver::testing::{
            toy_depth_model,
            toy_depth_model_card,
        },
        ops::images::source_maps::{
            SourceFrame,
            SourceMapFilter,
            SourceMapResize,
            maps_to_source,
        },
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
    /// own geometry, resized as the card says (bilinear, or bicubic), at its
    /// source's size; bilinear from a positive map, positive.
    #[test]
    #[serial]
    fn test_estimate_maps_each_image() {
        let device = cpu_device();
        let model = toy_depth_model();
        let bilinear = toy_depth_model_card();
        let mut bicubic = bilinear.clone();
        bicubic.try_depth_mut().unwrap().resize = SourceMapResize::bicubic(false);
        let images = seeded_tensor::<4>(8, [2, 3, 32, 32], Distribution::Default, &device);
        let geometry = geometries();
        let depth = model
            .forward_dense(images.clone())
            .try_take("depth")
            .unwrap()
            .maps;
        let [_, _, h, w] = depth[0].dims();
        assert_eq!([h, w], [16, 16]);
        for card in [bilinear, bicubic] {
            let resize = card.depth().resize;
            let maps = try_estimate_depth(&model, &card, images.clone(), &geometry).unwrap();
            for (b, (map, g)) in maps.iter().zip(&geometry).enumerate() {
                assert_eq!(map.size(), g.source);
                let frame = SourceFrame {
                    input: g.input,
                    content_offset: [0, 0],
                    content_size: g.resized,
                    size: g.source,
                };
                let want = tensor_to_vec_as::<f32, 3>(&maps_to_source(
                    depth[0].clone().narrow(0, b, 1).reshape([1, h, w]),
                    &frame,
                    resize,
                ));
                assert_eq!(map.values(), want, "{resize:?} image {b}");
                if resize.filter == SourceMapFilter::Bilinear {
                    assert!(map.values().iter().all(|&v| v > 0.0));
                }
                let [low, high] = map.range().unwrap();
                let mean = map.mean().unwrap();
                assert!(f64::from(low) <= mean && mean <= f64::from(high));
                assert_eq!(map.get(0, 0), map.values()[0]);
            }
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
            .message_contains("no depth task")
            .assert_err(&try_estimate_depth(
                &model,
                &bare,
                images.clone(),
                &geometry,
            ));
        ErrorMatcher::constraint().assert_err(&try_estimate_depth(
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
        other.try_depth_mut().unwrap().depth_set = "classes".to_string();
        ErrorMatcher::malformed()
            .message_contains("\"classes\"")
            .assert_err(&try_estimate_depth(&model, &other, images, &geometry));
    }
}
