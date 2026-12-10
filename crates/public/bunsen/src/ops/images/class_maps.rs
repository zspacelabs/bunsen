//! Class maps: a semantic segmenter's logits to a class per source pixel.

use burn::{
    Tensor,
    tensor::{
        DType,
        Int,
        module::interpolate,
        ops::{
            InterpolateMode,
            InterpolateOptions,
        },
    },
};

use crate::contracts::unpack_shape_contract;

/// The most resized logits one chunk of classes holds, in elements (1 GiB of
/// f32): a large class count at a large size is resized a few classes at a
/// time, well inside a device's largest buffer.
pub const CLASS_MAP_CHUNK_ELEMENTS: usize = 1 << 28;

/// An image's class map: each pixel of an image of `size` labelled with its
/// most likely class, from a model's logits over its input.
///
/// 1. The logits are resized to the model's `input` size, bilinearly
///    (half-pixel centres, no antialiasing);
/// 2. cut to the image's content in the input: `content_size` pixels from
///    `content_offset`, the span its eval transform drew the image into;
/// 3. resized to `size`, bilinearly, as in 1 (a resize to the same size is
///    none);
/// 4. each pixel's class is the arg-max over the classes. A model of one class
///    gives 1 where its logit is above 0, else 0.
///
/// Computed in f32 whatever the logits' dtype, in chunks of classes of at
/// most [`CLASS_MAP_CHUNK_ELEMENTS`] resized logits, the running maximum
/// carried between them (the same map). Ties go to the lower class across
/// chunks.
///
/// # Arguments
///
/// - `logits`: `[classes, h, w]`, one image's per-class logits.
/// - `input`: the model input's `[height, width]`.
/// - `content_offset`: the content's top-left `[y, x]` in the input.
/// - `content_size`: the content's `[height, width]` in the input.
/// - `size`: the class map's `[height, width]`: the source image's.
///
/// # Returns
///
/// `[height, width]` class indices.
///
/// # Panics
///
/// For no classes, an empty size, or a content span outside the input.
pub fn class_map(
    logits: Tensor<3>,
    input: [usize; 2],
    content_offset: [usize; 2],
    content_size: [usize; 2],
    size: [usize; 2],
) -> Tensor<2, Int> {
    let [height, width] = size;
    let per_chunk = (CLASS_MAP_CHUNK_ELEMENTS / (height * width).max(1)).max(1);
    class_map_in_chunks(logits, input, content_offset, content_size, size, per_chunk)
}

/// [`class_map`], `per_chunk` classes at a time.
fn class_map_in_chunks(
    logits: Tensor<3>,
    input: [usize; 2],
    content_offset: [usize; 2],
    content_size: [usize; 2],
    size: [usize; 2],
    per_chunk: usize,
) -> Tensor<2, Int> {
    let [classes, h, w] = unpack_shape_contract!(["classes", "h", "w"], &logits.dims());
    let [height, width] = size;
    assert!(classes > 0, "class_map: no classes");
    assert!(height > 0 && width > 0, "class_map: empty size {size:?}");
    for axis in 0..2 {
        assert!(
            content_size[axis] > 0 && content_offset[axis] + content_size[axis] <= input[axis],
            "class_map: content {content_size:?} at {content_offset:?} outside the input {input:?}"
        );
    }

    let resize = |x: Tensor<4>, to: [usize; 2]| {
        let [_, _, xh, xw] = x.dims();
        if [xh, xw] == to {
            return x;
        }
        interpolate(
            x,
            InterpolateOptions::new(InterpolateMode::Bilinear)
                .with_align_corners(false)
                .with_output_size(to),
        )
    };
    let chunk_logits = |first: usize, count: usize| -> Tensor<3> {
        let chunk = logits
            .clone()
            .narrow(0, first, count)
            .cast(DType::F32)
            .reshape([1, count, h, w]);
        let chunk = resize(chunk, input)
            .narrow(2, content_offset[0], content_size[0])
            .narrow(3, content_offset[1], content_size[1]);
        resize(chunk, size).reshape([count, height, width])
    };

    if classes == 1 {
        return chunk_logits(0, 1)
            .greater_elem(0.0)
            .int()
            .reshape([height, width]);
    }

    let mut best: Option<(Tensor<3>, Tensor<3, Int>)> = None;
    for first in (0..classes).step_by(per_chunk) {
        let count = per_chunk.min(classes - first);
        let (value, index) = chunk_logits(first, count).max_dim_with_indices(0);
        let index = index.add_scalar(first as i64);
        best = Some(match best {
            None => (value, index),
            Some((best_value, best_index)) => {
                let better = value.clone().greater(best_value.clone());
                (
                    best_value.mask_where(better.clone(), value),
                    best_index.mask_where(better, index),
                )
            }
        });
    }
    let (_, index) = best.expect("at least one class");
    index.reshape([height, width])
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use burn::tensor::Distribution;
    use serial_test::serial;

    use super::*;
    use crate::support::testing::{
        int_tensor_to_vec,
        performance_device,
        seeded_tensor,
        tensor_to_vec_as,
        torch_bilinear_resize,
    };

    /// The host's class map: each class resized to the input, cut to the
    /// content, resized to the size; then, per pixel, the best class and the
    /// margin over the runner-up.
    fn host_class_map(
        logits: &[f32],
        [classes, h, w]: [usize; 3],
        input: [usize; 2],
        [oy, ox]: [usize; 2],
        [ch, cw]: [usize; 2],
        size: [usize; 2],
    ) -> Vec<(usize, f32)> {
        let maps: Vec<Vec<f32>> = (0..classes)
            .map(|c| {
                let resized = torch_bilinear_resize(&logits[c * h * w..][..h * w], [h, w], input);
                let cut: Vec<f32> = (0..ch)
                    .flat_map(|y| resized[(oy + y) * input[1] + ox..][..cw].to_vec())
                    .collect();
                torch_bilinear_resize(&cut, [ch, cw], size)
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

    /// On seeded logits, the map is the host's at every pixel not within a
    /// hair of a tie, whole and in chunks of 2 classes (3 chunks, the last
    /// short): letterbox padding cut away, the content enlarged on one axis
    /// and shrunk on the other.
    #[test]
    #[serial]
    fn test_class_map_is_the_hosts() {
        let device = performance_device();
        let dims = [5, 6, 8];
        let (input, offset, content, size) = ([24, 32], [4, 0], [16, 32], [20, 12]);
        let logits = seeded_tensor::<3>(3, dims, Distribution::Normal(0.0, 1.0), &device);
        let want = host_class_map(
            &tensor_to_vec_as::<f32, 3>(&logits),
            dims,
            input,
            offset,
            content,
            size,
        );

        for per_chunk in [5, 2] {
            let got = int_tensor_to_vec(&class_map_in_chunks(
                logits.clone(),
                input,
                offset,
                content,
                size,
                per_chunk,
            ));
            assert_eq!(got.len(), size[0] * size[1]);
            let mut checked = 0;
            for (p, (&got, &(class, margin))) in got.iter().zip(&want).enumerate() {
                if margin < 1e-4 {
                    continue;
                }
                assert_eq!(got, class as i64, "chunks of {per_chunk}, pixel {p}");
                checked += 1;
            }
            assert!(checked > want.len() * 9 / 10);
        }
    }

    /// One class: 1 where the resized logit is above 0, else 0; with no
    /// resize at all when the input, the content and the size agree.
    #[test]
    #[serial]
    fn test_one_class_is_its_sign() {
        let device = performance_device();
        let logits = seeded_tensor::<3>(4, [1, 6, 8], Distribution::Normal(0.0, 1.0), &device);
        let host = tensor_to_vec_as::<f32, 3>(&logits);
        let got = int_tensor_to_vec(&class_map(logits, [6, 8], [0, 0], [6, 8], [6, 8]));
        let want: Vec<i64> = host.iter().map(|&v| i64::from(v > 0.0)).collect();
        assert_eq!(got, want);
    }

    /// A content span past the input's edge is refused.
    #[test]
    #[should_panic(expected = "outside the input")]
    fn test_the_content_must_fit() {
        let device = performance_device();
        let logits = Tensor::<3>::zeros([2, 3, 4], &device);
        class_map(logits, [24, 32], [10, 0], [16, 32], [4, 4]);
    }
}
