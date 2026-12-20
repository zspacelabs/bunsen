//! Class maps: a semantic segmenter's logits to a class per source pixel.
//!
//! ## Architecture
#![doc = architecture_doc!("class_maps/summary")]
//!
#![doc = architecture_doc!("class_maps/fcn")]
//!
#![doc = architecture_doc!("class_maps/resize")]
//!
#![doc = architecture_doc!("class_maps/source")]
//!
#![doc = architecture_doc!("class_maps/masks")]
//!
//! [mp:dense_heads/maps]: https://zspacelabs.ai/bunsen/book/modelopedia/d-heads.html#maps
//! [mp:depth_outputs/source]: https://zspacelabs.ai/bunsen/book/modelopedia/d-depth.html#source
//! [mp:mask_prototypes]: https://zspacelabs.ai/bunsen/book/modelopedia/d-masks.html
//! [mp:pyramid_fusion]: https://zspacelabs.ai/bunsen/book/modelopedia/d-pyramid.html
//! [ref:long2015fcn]: https://arxiv.org/abs/1411.4038
#![doc = embed_doc_image::embed_image!("fig:class_resize", "doc/architecture/fig/class_resize.svg")]

use burn::{
    Tensor,
    tensor::{
        DType,
        Int,
    },
};

use super::source_maps::{
    SourceFrame,
    SourceMapResize,
    try_maps_to_source,
};
use crate::{
    burner::{
        device::max_buffer_bytes,
        module::chunk_rows_under,
    },
    contracts::unpack_shape_contract,
    errors::{
        BunsenResult,
        ConstraintError,
        WithOkOrPanic,
    },
};

/// The most bytes of resized logits one chunk of a class map holds (1 GiB):
/// a large class count at a large size is resized a few classes at a time,
/// on a device with no buffer cap too.
pub const CLASS_MAP_CHUNK_BYTES: u64 = 1 << 30;

/// An image's class map: each pixel of the frame's source `size` labelled
/// with its most likely class, from a model's logits over its input.
///
/// 1. The logits are resized to the frame's `input` size, bilinearly
///    (half-pixel centres, no antialiasing);
/// 2. cut to the image's content in the input: `content_size` pixels from
///    `content_offset`;
/// 3. resized to the frame's `size`, bilinearly, as in 1 (a resize to the same
///    size is none);
/// 4. each pixel's class is the arg-max over the classes. A model of one class
///    gives 1 where its logit is above 0, else 0.
///
/// Steps 1-3 are [`try_maps_to_source`]'s, half-pixel.
///
/// Computed in f32 whatever the logits' dtype, in chunks of classes, the
/// running maximum carried between them (the same map; ties go to the lower
/// class across chunks). A chunk's resized logits, at the input's or the
/// source's size, whichever is larger, fit in [`CLASS_MAP_CHUNK_BYTES`] and in
/// one of the device's largest buffers ([`max_buffer_bytes`]), whichever is
/// smaller.
///
/// See the [errors convention](crate::errors#convention-try_x-and-x);
/// [`class_map`] is the panicking twin.
///
/// # Arguments
///
/// - `logits`: `[classes, h, w]`, one image's per-class logits.
/// - `frame`: the image's place in the input, and its size.
///
/// # Returns
///
/// `[height, width]` class indices, `[height, width]` the frame's `size`.
///
/// # Errors
///
/// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for no classes,
/// empty logits, or an invalid frame ([`SourceFrame::try_validate`]).
pub fn try_class_map(
    logits: Tensor<3>,
    frame: &SourceFrame,
) -> BunsenResult<Tensor<2, Int>> {
    let max_bytes = max_buffer_bytes(&logits.device())
        .map_or(CLASS_MAP_CHUNK_BYTES, |cap| cap.min(CLASS_MAP_CHUNK_BYTES));
    try_class_map_under(logits, frame, Some(max_bytes))
}

/// An image's class map: each pixel of the frame's source `size` labelled
/// with its most likely class.
///
/// The panicking twin of [`try_class_map`].
///
/// # Panics
///
/// With [`try_class_map`]'s error report, for no classes, empty logits, or
/// an invalid frame.
pub fn class_map(
    logits: Tensor<3>,
    frame: &SourceFrame,
) -> Tensor<2, Int> {
    try_class_map(logits, frame).ok_or_panic()
}

/// The classes per chunk of a class map of `classes` classes in `frame`,
/// each chunk's largest resized logits within `max_bytes` (as even as that
/// allows); all of them when `max_bytes` is `None` or they fit.
fn chunk_classes(
    classes: usize,
    frame: &SourceFrame,
    max_bytes: Option<u64>,
) -> usize {
    let [[ih, iw], [h, w]] = [frame.input, frame.size];
    let class_bytes = (ih * iw).max(h * w) * DType::F32.size();
    max_bytes
        .and_then(|max_bytes| chunk_rows_under(classes, class_bytes, max_bytes))
        .unwrap_or(classes)
}

/// [`try_class_map`], in chunks of classes within `max_bytes`
/// ([`chunk_classes`]).
fn try_class_map_under(
    logits: Tensor<3>,
    frame: &SourceFrame,
    max_bytes: Option<u64>,
) -> BunsenResult<Tensor<2, Int>> {
    let [classes] = unpack_shape_contract!(["classes", "h", "w"], &logits.dims(), &["classes"]);
    if classes == 0 {
        return Err(ConstraintError::zero_or_empty("try_class_map", "logits").into());
    }
    frame.try_validate()?;
    let [height, width] = frame.size;
    let chunk_logits = |first: usize, count: usize| -> BunsenResult<Tensor<3>> {
        try_maps_to_source(
            logits.clone().narrow(0, first, count),
            frame,
            SourceMapResize::bilinear(false),
        )
    };

    if classes == 1 {
        return Ok(chunk_logits(0, 1)?
            .greater_elem(0.0)
            .int()
            .reshape([height, width]));
    }

    let per_chunk = chunk_classes(classes, frame, max_bytes);
    let (mut best_value, mut best_index) =
        chunk_logits(0, per_chunk.min(classes))?.max_dim_with_indices(0);
    for first in (per_chunk..classes).step_by(per_chunk) {
        let count = per_chunk.min(classes - first);
        let (value, index) = chunk_logits(first, count)?.max_dim_with_indices(0);
        let index = index.add_scalar(first as i64);
        let better = value.clone().greater(best_value.clone());
        best_value = best_value.mask_where(better.clone(), value);
        best_index = best_index.mask_where(better, index);
    }
    Ok(best_index.reshape([height, width]))
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use burn::tensor::Distribution;
    use serial_test::serial;

    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        support::testing::{
            guarded_performance_device,
            int_tensor_to_vec,
            seeded_tensor,
            tensor_to_vec_as,
            torch_bilinear_resize,
        },
    };

    /// The letterboxed frame the tests use: padding cut away, the content
    /// enlarged on one axis and shrunk on the other.
    const LETTERBOX: SourceFrame = SourceFrame {
        input: [24, 32],
        content_offset: [4, 0],
        content_size: [16, 32],
        size: [20, 12],
    };

    /// The host's class map: each class resized to the input, cut to the
    /// content, resized to the size; then, per pixel, the best class and the
    /// margin over the runner-up.
    fn host_class_map(
        logits: &[f32],
        [classes, h, w]: [usize; 3],
        frame: &SourceFrame,
    ) -> Vec<(usize, f32)> {
        let SourceFrame {
            input,
            content_offset: [oy, ox],
            content_size: [ch, cw],
            size,
        } = *frame;
        let maps: Vec<Vec<f32>> = (0..classes)
            .map(|c| {
                let resized =
                    torch_bilinear_resize(&logits[c * h * w..][..h * w], [h, w], input, false);
                let cut: Vec<f32> = (0..ch)
                    .flat_map(|y| resized[(oy + y) * input[1] + ox..][..cw].to_vec())
                    .collect();
                torch_bilinear_resize(&cut, [ch, cw], size, false)
            })
            .collect();
        (0..size[0] * size[1])
            .map(|p| {
                let mut order: Vec<usize> = (0..classes).collect();
                order.sort_by(|&a, &b| maps[b][p].total_cmp(&maps[a][p]));
                let margin = if classes > 1 {
                    maps[order[0]][p] - maps[order[1]][p]
                } else {
                    maps[0][p].abs()
                };
                (order[0], margin)
            })
            .collect()
    }

    /// A chunk's classes are as many as the budget holds at the larger of the
    /// input's and the source's sizes in f32, as even as that allows; all of
    /// them with no budget, or one that holds them.
    #[test]
    fn test_chunk_classes() {
        // The input's 24x32 is the larger: 3072 bytes a class.
        let class_bytes = 24 * 32 * 4;
        assert_eq!(chunk_classes(5, &LETTERBOX, None), 5);
        assert_eq!(chunk_classes(5, &LETTERBOX, Some(5 * class_bytes)), 5);
        assert_eq!(chunk_classes(5, &LETTERBOX, Some(4 * class_bytes)), 3);
        assert_eq!(chunk_classes(5, &LETTERBOX, Some(2 * class_bytes)), 2);
        assert_eq!(chunk_classes(5, &LETTERBOX, Some(1)), 1);
        // A source larger than the input sets the size.
        let enlarged = SourceFrame {
            size: [40, 40],
            ..LETTERBOX
        };
        assert_eq!(chunk_classes(5, &enlarged, Some(2 * class_bytes)), 1);
    }

    /// On seeded logits, the map is the host's at every pixel not within a
    /// hair of a tie, with no budget and with one of 2 classes (3 chunks, the
    /// last short).
    #[test]
    #[serial]
    fn test_class_map_is_the_hosts() {
        let (device, _memory) = guarded_performance_device();
        let dims = [5, 6, 8];
        let logits = seeded_tensor::<3>(3, dims, Distribution::Normal(0.0, 1.0), &device);
        let want = host_class_map(&tensor_to_vec_as::<f32, 3>(&logits), dims, &LETTERBOX);

        let two_classes = Some(2 * 24 * 32 * 4);
        assert_eq!(chunk_classes(5, &LETTERBOX, two_classes), 2);
        let size = LETTERBOX.size;
        for max_bytes in [None, two_classes] {
            let got = int_tensor_to_vec(
                &try_class_map_under(logits.clone(), &LETTERBOX, max_bytes).unwrap(),
            );
            assert_eq!(got.len(), size[0] * size[1]);
            let mut checked = 0;
            for (p, (&got, &(class, margin))) in got.iter().zip(&want).enumerate() {
                if margin < 1e-4 {
                    continue;
                }
                assert_eq!(got, class as i64, "budget {max_bytes:?}, pixel {p}");
                checked += 1;
            }
            assert!(checked > want.len() * 9 / 10);
        }
    }

    /// Whatever the budget, the map is the same, pixel for pixel.
    #[test]
    #[serial]
    fn test_chunking_keeps_the_map() {
        let (device, _memory) = guarded_performance_device();
        let logits = seeded_tensor::<3>(6, [7, 6, 8], Distribution::Normal(0.0, 1.0), &device);
        let whole =
            int_tensor_to_vec(&try_class_map_under(logits.clone(), &LETTERBOX, None).unwrap());
        for classes in 1..=4 {
            let max_bytes = Some(classes * 24 * 32 * 4);
            let got = int_tensor_to_vec(
                &try_class_map_under(logits.clone(), &LETTERBOX, max_bytes).unwrap(),
            );
            assert_eq!(got, whole, "budget of {classes} classes");
        }
    }

    /// One class: 1 where the resized logit is above 0, else 0; with no
    /// resize at all when the input, the content and the size agree.
    #[test]
    #[serial]
    fn test_one_class_is_its_sign() {
        let (device, _memory) = guarded_performance_device();
        let logits = seeded_tensor::<3>(4, [1, 6, 8], Distribution::Normal(0.0, 1.0), &device);
        let host = tensor_to_vec_as::<f32, 3>(&logits);
        let frame = SourceFrame {
            input: [6, 8],
            content_offset: [0, 0],
            content_size: [6, 8],
            size: [6, 8],
        };
        let got = int_tensor_to_vec(&class_map(logits, &frame));
        let want: Vec<i64> = host.iter().map(|&v| i64::from(v > 0.0)).collect();
        assert_eq!(got, want);
    }

    /// A content span past the input's edge, and no classes, are refused.
    #[test]
    #[serial]
    fn test_refusals() {
        let (device, _memory) = guarded_performance_device();
        let logits = Tensor::<3>::zeros([2, 3, 4], &device);
        let outside = SourceFrame {
            content_offset: [10, 0],
            ..LETTERBOX
        };
        ErrorMatcher::constraint()
            .constraint_on("SourceFrame", "content_size")
            .assert_err(&try_class_map(logits, &outside));
        ErrorMatcher::constraint()
            .constraint_on("try_class_map", "logits")
            .assert_err(&try_class_map(
                Tensor::<3>::zeros([0, 3, 4], &device),
                &LETTERBOX,
            ));
    }

    /// The panicking twin panics with the refusal's report.
    #[test]
    #[serial]
    #[should_panic(expected = "must be <= input")]
    fn test_the_content_must_fit() {
        let (device, _memory) = guarded_performance_device();
        let logits = Tensor::<3>::zeros([2, 3, 4], &device);
        let outside = SourceFrame {
            content_offset: [10, 0],
            ..LETTERBOX
        };
        class_map(logits, &outside);
    }
}
