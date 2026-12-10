//! Source maps: a dense model's maps over its input, back on the source
//! image.

use burn::{
    Tensor,
    tensor::{
        DType,
        module::interpolate,
        ops::{
            InterpolateMode,
            InterpolateOptions,
        },
    },
};

use crate::contracts::unpack_shape_contract;

/// One image's maps over a model's input, on its source image instead: the
/// steps a dense predictor's postprocessing takes.
///
/// 1. The maps are resized to the model's `input` size, bilinearly, without
///    antialiasing;
/// 2. cut to the image's content in the input: `content_size` pixels from
///    `content_offset`, the span its eval transform drew the image into (the
///    whole input, for a transform that stretches);
/// 3. resized to `size`, as in 1.
///
/// Each resize either places samples at half-pixel centres (torch's
/// `align_corners=False`) or aligns the corner pixels of its input and
/// output (`align_corners=True`), as the model's reference resizes. A resize
/// to the same size is none. Both resizes run; their composition is not one
/// resize. Computed in f32, whatever the maps' dtype.
///
/// # Arguments
///
/// - `maps`: `[channels, h, w]`, one image's maps.
/// - `input`: the model input's `[height, width]`.
/// - `content_offset`: the content's top-left `[y, x]` in the input.
/// - `content_size`: the content's `[height, width]` in the input.
/// - `size`: the result's `[height, width]`: the source image's.
/// - `align_corners`: whether the resizes align corners, rather than place
///   half-pixel centres.
///
/// # Returns
///
/// `[channels, height, width]`, f32.
///
/// # Panics
///
/// For an empty size, or a content span outside the input.
pub fn maps_to_source(
    maps: Tensor<3>,
    input: [usize; 2],
    content_offset: [usize; 2],
    content_size: [usize; 2],
    size: [usize; 2],
    align_corners: bool,
) -> Tensor<3> {
    let [channels, h, w] = unpack_shape_contract!(["channels", "h", "w"], &maps.dims());
    let [height, width] = size;
    assert!(
        height > 0 && width > 0,
        "maps_to_source: empty size {size:?}"
    );
    for axis in 0..2 {
        assert!(
            content_size[axis] > 0 && content_offset[axis] + content_size[axis] <= input[axis],
            "maps_to_source: content {content_size:?} at {content_offset:?} outside the input \
             {input:?}"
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
                .with_align_corners(align_corners)
                .with_output_size(to),
        )
    };
    let maps = maps.cast(DType::F32).reshape([1, channels, h, w]);
    let content = resize(maps, input)
        .narrow(2, content_offset[0], content_size[0])
        .narrow(3, content_offset[1], content_size[1]);
    resize(content, size).reshape([channels, height, width])
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use burn::tensor::Distribution;
    use serial_test::serial;

    use super::*;
    use crate::support::testing::{
        performance_device,
        seeded_tensor,
        tensor_to_vec_as,
        torch_bilinear_resize,
        torch_bilinear_resize_corners,
    };

    /// The host's: each map resized to the input, cut to the content,
    /// resized to the size.
    fn host(
        maps: &[f32],
        [channels, h, w]: [usize; 3],
        input: [usize; 2],
        [oy, ox]: [usize; 2],
        [ch, cw]: [usize; 2],
        size: [usize; 2],
        align_corners: bool,
    ) -> Vec<f32> {
        let resize = if align_corners {
            torch_bilinear_resize_corners
        } else {
            torch_bilinear_resize
        };
        (0..channels)
            .flat_map(|c| {
                let resized = resize(&maps[c * h * w..][..h * w], [h, w], input);
                let cut: Vec<f32> = (0..ch)
                    .flat_map(|y| resized[(oy + y) * input[1] + ox..][..cw].to_vec())
                    .collect();
                resize(&cut, [ch, cw], size)
            })
            .collect()
    }

    /// On seeded maps, both alignments are the host's: letterbox padding cut
    /// away, the content enlarged on one axis and shrunk on the other; and a
    /// stretch's whole input, enlarged on both.
    #[test]
    #[serial]
    fn test_maps_to_source_is_the_hosts() {
        let device = performance_device();
        let dims = [2, 6, 8];
        let maps = seeded_tensor::<3>(5, dims, Distribution::Normal(0.0, 1.0), &device);
        let host_maps = tensor_to_vec_as::<f32, 3>(&maps);
        for (input, offset, content, size) in [
            ([24, 32], [4, 0], [16, 32], [20, 12]),
            ([24, 32], [0, 0], [24, 32], [37, 51]),
        ] {
            for align_corners in [false, true] {
                let got = maps_to_source(maps.clone(), input, offset, content, size, align_corners);
                assert_eq!(got.dims(), [2, size[0], size[1]]);
                let got = tensor_to_vec_as::<f32, 3>(&got);
                let want = host(
                    &host_maps,
                    dims,
                    input,
                    offset,
                    content,
                    size,
                    align_corners,
                );
                for (k, (a, e)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (a - e).abs() < 1e-5,
                        "{size:?}, corners {align_corners}, {k}: {a} vs {e}"
                    );
                }
            }
        }
    }

    /// A content span past the input's edge is refused.
    #[test]
    #[should_panic(expected = "outside the input")]
    fn test_the_content_must_fit() {
        let device = performance_device();
        let maps = Tensor::<3>::zeros([2, 3, 4], &device);
        maps_to_source(maps, [24, 32], [10, 0], [16, 32], [4, 4], true);
    }
}
