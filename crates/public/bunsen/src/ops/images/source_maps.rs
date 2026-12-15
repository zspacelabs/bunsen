//! Source maps: a dense model's maps over its input, back on the source
//! image.

use alloc::format;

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

use crate::{
    contracts::unpack_shape_contract,
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
        WithOkOrPanic,
    },
};

/// Where an image sits in a dense model's input, and the image's own size:
/// the geometry that brings a map over the input back onto the source image
/// ([`try_maps_to_source`],
/// [`try_class_map`](super::class_maps::try_class_map)).
///
/// The content is the span of the input the image's eval transform drew the
/// image into: `content_size` pixels from `content_offset` (the whole input,
/// for a transform that stretches).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceFrame {
    /// The model input's `[height, width]`.
    pub input: [usize; 2],

    /// The content's top-left `[y, x]` in the input.
    pub content_offset: [usize; 2],

    /// The content's `[height, width]` in the input.
    pub content_size: [usize; 2],

    /// The source image's `[height, width]`: the size a map is brought back
    /// to.
    pub size: [usize; 2],
}

impl SourceFrame {
    /// Validates the frame: a nonempty size, and a nonempty content span
    /// inside the input.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause on `SourceFrame`'s `size` or
    /// `content_size`.
    pub fn try_validate(&self) -> BunsenResult<()> {
        if self.size.contains(&0) {
            return Err(ConstraintError::zero_or_empty("SourceFrame", "size").into());
        }
        if self.content_size.contains(&0) {
            return Err(ConstraintError::zero_or_empty("SourceFrame", "content_size").into());
        }
        let end =
            [0, 1].map(|axis| self.content_offset[axis].saturating_add(self.content_size[axis]));
        if end[0] > self.input[0] || end[1] > self.input[1] {
            return Err(ConstraintError::new(
                "SourceFrame",
                "content_size",
                Rule::Relation {
                    lhs: ("content_offset + content_size".into(), format!("{end:?}")),
                    op: "<=",
                    rhs: ("input".into(), format!("{:?}", self.input)),
                },
            )
            .into());
        }
        Ok(())
    }
}

/// One image's maps over a model's input, on its source image instead: the
/// steps a dense predictor's postprocessing takes.
///
/// 1. The maps are resized to the frame's `input` size, bilinearly, without
///    antialiasing;
/// 2. cut to the image's content in the input: `content_size` pixels from
///    `content_offset`;
/// 3. resized to the frame's `size`, as in 1.
///
/// Each resize either places samples at half-pixel centres (torch's
/// `align_corners=False`) or aligns the corner pixels of its input and
/// output (`align_corners=True`), as the model's reference resizes. A resize
/// to the same size is none. Both resizes run; their composition is not one
/// resize. Computed in f32, whatever the maps' dtype.
///
/// See the [errors convention](crate::errors#convention-try_x-and-x);
/// [`maps_to_source`] is the panicking twin.
///
/// # Arguments
///
/// - `maps`: `[channels, h, w]`, one image's maps.
/// - `frame`: the image's place in the input, and its size.
/// - `align_corners`: whether the resizes align corners, rather than place
///   half-pixel centres.
///
/// # Returns
///
/// `[channels, height, width]`, f32, `[height, width]` the frame's `size`.
///
/// # Errors
///
/// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for empty maps or
/// an invalid frame ([`SourceFrame::try_validate`]).
pub fn try_maps_to_source(
    maps: Tensor<3>,
    frame: &SourceFrame,
    align_corners: bool,
) -> BunsenResult<Tensor<3>> {
    let [channels, h, w] = unpack_shape_contract!(["channels", "h", "w"], &maps.dims());
    if channels == 0 || h == 0 || w == 0 {
        return Err(ConstraintError::zero_or_empty("try_maps_to_source", "maps").into());
    }
    frame.try_validate()?;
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
    let [height, width] = frame.size;
    let maps = maps.cast(DType::F32).reshape([1, channels, h, w]);
    let content = resize(maps, frame.input)
        .narrow(2, frame.content_offset[0], frame.content_size[0])
        .narrow(3, frame.content_offset[1], frame.content_size[1]);
    Ok(resize(content, frame.size).reshape([channels, height, width]))
}

/// One image's maps over a model's input, on its source image instead.
///
/// The panicking twin of [`try_maps_to_source`].
///
/// # Panics
///
/// With [`try_maps_to_source`]'s error report, for empty maps or an invalid
/// frame.
pub fn maps_to_source(
    maps: Tensor<3>,
    frame: &SourceFrame,
    align_corners: bool,
) -> Tensor<3> {
    try_maps_to_source(maps, frame, align_corners).ok_or_panic()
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
            seeded_tensor,
            tensor_to_vec_as,
            torch_bilinear_resize,
        },
    };

    /// The host's: each map resized to the input, cut to the content,
    /// resized to the size.
    fn host(
        maps: &[f32],
        [channels, h, w]: [usize; 3],
        frame: &SourceFrame,
        align_corners: bool,
    ) -> Vec<f32> {
        let SourceFrame {
            input,
            content_offset: [oy, ox],
            content_size: [ch, cw],
            size,
        } = *frame;
        let resize = |map: &[f32], from, to| torch_bilinear_resize(map, from, to, align_corners);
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
        let (device, _memory) = guarded_performance_device();
        let dims = [2, 6, 8];
        let maps = seeded_tensor::<3>(5, dims, Distribution::Normal(0.0, 1.0), &device);
        let host_maps = tensor_to_vec_as::<f32, 3>(&maps);
        for frame in [
            SourceFrame {
                input: [24, 32],
                content_offset: [4, 0],
                content_size: [16, 32],
                size: [20, 12],
            },
            SourceFrame {
                input: [24, 32],
                content_offset: [0, 0],
                content_size: [24, 32],
                size: [37, 51],
            },
        ] {
            let size = frame.size;
            for align_corners in [false, true] {
                let got = maps_to_source(maps.clone(), &frame, align_corners);
                assert_eq!(got.dims(), [2, size[0], size[1]]);
                let got = tensor_to_vec_as::<f32, 3>(&got);
                let want = host(&host_maps, dims, &frame, align_corners);
                for (k, (a, e)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (a - e).abs() < 1e-5,
                        "{size:?}, corners {align_corners}, {k}: {a} vs {e}"
                    );
                }
            }
        }
    }

    /// A content span past the input's edge, an empty content span or size,
    /// and empty maps are refused.
    #[test]
    #[serial]
    fn test_refusals() {
        let (device, _memory) = guarded_performance_device();
        let maps = Tensor::<3>::zeros([2, 3, 4], &device);
        let frame = SourceFrame {
            input: [24, 32],
            content_offset: [10, 0],
            content_size: [16, 32],
            size: [4, 4],
        };
        ErrorMatcher::constraint()
            .constraint_on("SourceFrame", "content_size")
            .message_contains(
                "content_offset + content_size ([26, 32]) must be <= input ([24, 32])",
            )
            .assert_err(&try_maps_to_source(maps.clone(), &frame, true));
        let empty_content = SourceFrame {
            content_offset: [0, 0],
            content_size: [0, 32],
            ..frame
        };
        ErrorMatcher::constraint()
            .constraint_on("SourceFrame", "content_size")
            .assert_err(&try_maps_to_source(maps.clone(), &empty_content, true));
        let empty_size = SourceFrame {
            content_offset: [0, 0],
            size: [4, 0],
            ..frame
        };
        ErrorMatcher::constraint()
            .constraint_on("SourceFrame", "size")
            .assert_err(&try_maps_to_source(maps, &empty_size, true));
        let fits = SourceFrame {
            content_offset: [0, 0],
            ..frame
        };
        ErrorMatcher::constraint()
            .constraint_on("try_maps_to_source", "maps")
            .assert_err(&try_maps_to_source(
                Tensor::<3>::zeros([0, 3, 4], &device),
                &fits,
                true,
            ));
    }

    /// The panicking twin panics with the refusal's report.
    #[test]
    #[serial]
    #[should_panic(expected = "must be <= input")]
    fn test_the_content_must_fit() {
        let (device, _memory) = guarded_performance_device();
        let maps = Tensor::<3>::zeros([2, 3, 4], &device);
        let frame = SourceFrame {
            input: [24, 32],
            content_offset: [10, 0],
            content_size: [16, 32],
            size: [4, 4],
        };
        maps_to_source(maps, &frame, true);
    }
}
