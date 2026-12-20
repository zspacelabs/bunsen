//! Dense box decoding: a pyramid's raw maps to boxes at grid points.

use alloc::{
    format,
    vec,
    vec::Vec,
};

use burn::{
    Tensor,
    config::Config,
    tensor::{
        DType,
        TensorData,
        activation::softmax,
    },
};

use crate::errors::{
    BunsenResult,
    ConstraintError,
    Rule,
};

/// How a box tower encodes the distances from a grid point to its box's
/// four sides (left, top, right, bottom), in the level's cells.
#[derive(Config, Debug, Copy, PartialEq, Eq)]
pub enum BoxDistanceEncoding {
    /// Each side's distance as a distribution over the values `0..bins`:
    /// `bins` logits per side, softmaxed; the distance is the expectation.
    Binned(usize),

    /// Each side's distance itself: one channel per side, in cells, used as
    /// it is (no softmax, no cap).
    Direct,
}

impl BoxDistanceEncoding {
    /// The box tower's channels: four sides' worth.
    pub fn channels(&self) -> usize {
        match self {
            Self::Binned(bins) => 4 * bins,
            Self::Direct => 4,
        }
    }
}

/// How a dense detector's raw box maps decode to boxes.
#[derive(Config, Debug, PartialEq)]
pub struct BoxDecodeConfig {
    /// The distance encoding.
    pub distances: BoxDistanceEncoding,

    /// Where a grid point sits in its cell, as a fraction of the cell on
    /// both axes: its centre at `0.5`.
    #[config(default = 0.5)]
    pub grid_offset: f64,
}

impl BoxDecodeConfig {
    /// Validates the config: at least one bin, a grid offset in `[0, 1]`.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause.
    pub fn try_validate(&self) -> BunsenResult<()> {
        if self.distances == BoxDistanceEncoding::Binned(0) {
            return Err(ConstraintError::zero_or_empty("BoxDecodeConfig", "distances").into());
        }
        if !(0.0..=1.0).contains(&self.grid_offset) {
            return Err(ConstraintError::out_of_range(
                "BoxDecodeConfig",
                "grid_offset",
                self.grid_offset,
                "[0, 1]",
            )
            .into());
        }
        Ok(())
    }
}

/// A pyramid's per-level maps as one map over every level's points: each
/// `[batch, channels, height_l, width_l]` flattened row by row, the levels
/// concatenated finest first.
///
/// # Returns
///
/// `[batch, channels, points]`, `points` the sum of `height_l · width_l`.
///
/// # Panics
///
/// When `maps` is empty, or the maps' batches or channels differ.
pub fn flatten_levels(maps: &[Tensor<4>]) -> Tensor<3> {
    assert!(!maps.is_empty(), "flatten_levels needs at least one level");
    Tensor::cat(
        maps.iter()
            .map(|m| {
                let [batch, channels, height, width] = m.dims();
                m.clone().reshape([batch, channels, height * width])
            })
            .collect(),
        2,
    )
}

/// The grid points of levels of `shapes` (`[height, width]` each, finest
/// first) at `strides` (`[height, width]`), in input pixels, and each
/// point's stride; as [`flatten_levels`] orders them.
///
/// # Returns
///
/// `(centres, strides)`, each `[1, 2, points]`: `(x, y)` rows. A point in
/// cell `(i, j)` of a level of stride `(sh, sw)` is at
/// `((j + offset) · sw, (i + offset) · sh)`.
///
/// # Errors
///
/// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) when `shapes` and
/// `strides` differ in length.
pub fn try_grid_points(
    shapes: &[[usize; 2]],
    strides: &[[usize; 2]],
    offset: f64,
    device: &burn::tensor::Device,
) -> BunsenResult<(Tensor<3>, Tensor<3>)> {
    if shapes.len() != strides.len() {
        return Err(ConstraintError::new(
            "try_grid_points",
            "strides",
            Rule::Relation {
                lhs: ("strides".into(), format!("{}", strides.len())),
                op: "==",
                rhs: ("levels".into(), format!("{}", shapes.len())),
            },
        )
        .into());
    }
    let points: usize = shapes.iter().map(|[h, w]| h * w).sum();
    let (mut xs, mut ys) = (Vec::with_capacity(points), Vec::with_capacity(points));
    let (mut sxs, mut sys) = (Vec::with_capacity(points), Vec::with_capacity(points));
    for (&[height, width], &[sh, sw]) in shapes.iter().zip(strides) {
        for i in 0..height {
            for j in 0..width {
                xs.push(((j as f64 + offset) * sw as f64) as f32);
                ys.push(((i as f64 + offset) * sh as f64) as f32);
                sxs.push(sw as f32);
                sys.push(sh as f32);
            }
        }
    }
    let rows = |a: Vec<f32>, b: Vec<f32>| {
        let mut data = a;
        data.extend(b);
        Tensor::<3>::from_data(TensorData::new(data, [1, 2, points]), device).cast(DType::F32)
    };
    Ok((rows(xs, ys), rows(sxs, sys)))
}

/// Each side's distance from binned logits: a softmax over each side's
/// `bins` values, then the expectation over `0..bins`.
///
/// # Arguments
///
/// - `raw`: `[batch, 4 · bins, points]`, the four sides' bins in order.
///
/// # Returns
///
/// `[batch, 4, points]`: left, top, right, bottom, in cells.
pub fn binned_distances(
    raw: Tensor<3>,
    bins: usize,
) -> Tensor<3> {
    let [batch, channels, points] = raw.dims();
    assert_eq!(
        channels,
        4 * bins,
        "binned distances take 4 · {bins} channels, not {channels}"
    );
    let probs = softmax(raw.reshape([batch, 4, bins, points]), 2);
    let values = Tensor::<1>::from_data(
        TensorData::new((0..bins).map(|b| b as f32).collect::<Vec<_>>(), [bins]),
        &probs.device(),
    )
    .cast(probs.dtype())
    .reshape([1, 1, bins, 1]);
    (probs * values).sum_dim(2).reshape([batch, 4, points])
}

/// Boxes from each point's distances to its box's sides.
///
/// # Arguments
///
/// - `distances`: `[batch, 4, points]`: left, top, right, bottom, in cells.
/// - `centres`, `strides`: [`try_grid_points`]'s.
///
/// # Returns
///
/// `[batch, 4, points]`: corners `x1, y1, x2, y2` in input pixels.
///
/// # Panics
///
/// In debug and test builds, when the shapes disagree: `distances`
/// `[batch, 4, points]`, `centres` and `strides` `[1, 2, points]`.
pub fn distances_to_boxes(
    distances: Tensor<3>,
    centres: Tensor<3>,
    strides: Tensor<3>,
) -> Tensor<3> {
    #[cfg(any(debug_assertions, test))]
    {
        let [points] = crate::contracts::unpack_shape_contract!(
            ["batch", "four", "points"],
            &distances.dims(),
            &["points"],
            &[("four", 4)]
        );
        for grid in [&centres, &strides] {
            crate::contracts::assert_shape_contract!(
                ["one", "two", "points"],
                &grid.dims(),
                &[("one", 1), ("two", 2), ("points", points)]
            );
        }
    }
    let lt = distances.clone().narrow(1, 0, 2) * strides.clone();
    let rb = distances.narrow(1, 2, 2) * strides;
    Tensor::cat(vec![centres.clone() - lt, centres + rb], 1)
}

/// A dense detector's boxes, decoded from its raw box maps.
///
/// # Arguments
///
/// - `box_maps`: one `[batch, channels, height_l, width_l]` raw map per level,
///   finest first; `channels` the encoding's.
/// - `strides`: each level's stride, `[height, width]`.
/// - `config`: the decode.
///
/// # Returns
///
/// `[batch, 4, points]` corners in input pixels, in f32, in
/// [`flatten_levels`]'s point order.
///
/// # Errors
///
/// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for an invalid
/// config, no maps, a map count other than the strides', or maps of the
/// wrong channels or of another batch than the first's.
pub fn try_decode_boxes(
    box_maps: &[Tensor<4>],
    strides: &[[usize; 2]],
    config: &BoxDecodeConfig,
) -> BunsenResult<Tensor<3>> {
    config.try_validate()?;
    let Some(first) = box_maps.first() else {
        return Err(ConstraintError::zero_or_empty("try_decode_boxes", "box_maps").into());
    };
    let batch = first.dims()[0];
    let channels = config.distances.channels();
    for (level, map) in box_maps.iter().enumerate() {
        let [map_batch, map_channels, _, _] = map.dims();
        for (name, value, (rhs, want)) in [
            ("channels", map_channels, ("the encoding's", channels)),
            ("batch", map_batch, ("box_maps[0]'s", batch)),
        ] {
            if value != want {
                return Err(ConstraintError::new(
                    "try_decode_boxes",
                    format!("box_maps[{level}]"),
                    Rule::Relation {
                        lhs: (name.into(), format!("{value}")),
                        op: "==",
                        rhs: (rhs.into(), format!("{want}")),
                    },
                )
                .into());
            }
        }
    }
    let shapes: Vec<[usize; 2]> = box_maps
        .iter()
        .map(|m| [m.dims()[2], m.dims()[3]])
        .collect();
    let device = first.device();
    let (centres, point_strides) = try_grid_points(&shapes, strides, config.grid_offset, &device)?;
    // Corners reach hundreds of pixels: a half-precision map decodes in f32.
    let raw = flatten_levels(box_maps).cast(DType::F32);
    let distances = match config.distances {
        BoxDistanceEncoding::Binned(bins) => binned_distances(raw, bins),
        BoxDistanceEncoding::Direct => raw,
    };
    Ok(distances_to_boxes(distances, centres, point_strides))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        support::testing::{
            ROUNDING,
            assert_tensor_close_to_vec,
            cpu_device,
            tensor_to_vec_as,
        },
    };

    /// Points run finest level first, each row by row, at their cells'
    /// centres times the level's stride.
    #[test]
    fn test_grid_points() {
        let device = cpu_device();
        let (centres, strides) =
            try_grid_points(&[[2, 3], [1, 2]], &[[8, 8], [16, 16]], 0.5, &device).unwrap();
        assert_eq!(centres.dims(), [1, 2, 8]);
        assert_eq!(
            tensor_to_vec_as::<f32, _>(&centres),
            vec![
                4.0, 12.0, 20.0, 4.0, 12.0, 20.0, 8.0, 24.0, // x
                4.0, 4.0, 4.0, 12.0, 12.0, 12.0, 8.0, 8.0, // y
            ]
        );
        assert_eq!(
            tensor_to_vec_as::<f32, _>(&strides),
            vec![
                8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 16.0, 16.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 16.0, 16.0
            ]
        );
        ErrorMatcher::constraint()
            .constraint_on("try_grid_points", "strides")
            .assert_err(&try_grid_points(&[[2, 3]], &[], 0.5, &device));
    }

    /// A side whose logits pick one bin decodes to that bin; even logits to
    /// the bins' mean.
    #[test]
    fn test_binned_distances() {
        let device = cpu_device();
        // One point, 4 bins per side: left picks 3, top 0, right even, bottom
        // 1.
        let mut logits = vec![0.0f32; 16];
        logits[3] = 100.0;
        logits[4] = 100.0;
        logits[13] = 100.0;
        let raw = Tensor::<3>::from_data(TensorData::new(logits, [1, 16, 1]), &device);
        let d = binned_distances(raw, 4);
        assert_tensor_close_to_vec(&d, &[3.0, 0.0, 1.5, 1.0], ROUNDING);
    }

    /// Corners are the point minus left and top, plus right and bottom,
    /// each times the stride.
    #[test]
    fn test_distances_to_boxes() {
        let device = cpu_device();
        let (centres, strides) = try_grid_points(&[[1, 1]], &[[8, 16]], 0.5, &device).unwrap();
        let d = Tensor::<3>::from_data(
            TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0], [1, 4, 1]),
            &device,
        );
        // The point is (8, 4): x1 = 8 - 16, y1 = 4 - 16, x2 = 8 + 48, y2 = 4 +
        // 32.
        assert_eq!(
            tensor_to_vec_as::<f32, _>(&distances_to_boxes(d, centres, strides)),
            vec![-8.0, -12.0, 56.0, 36.0]
        );
    }

    /// Direct distances decode as they are: a point's corners are its centre
    /// less its left and top values and plus its right and bottom ones, in
    /// its level's cells; a value past 15 cells is not capped.
    #[test]
    fn test_direct_distances() {
        let device = cpu_device();
        // One level of 1x2 cells at stride 8; then one of 1x1 at stride 16.
        let fine = Tensor::<4>::from_data(
            TensorData::new(
                vec![1.0f32, 2.0, 0.5, 0.25, 1.0, 20.0, 3.0, 0.0],
                [1, 4, 1, 2],
            ),
            &device,
        );
        let coarse = Tensor::<4>::from_data(
            TensorData::new(vec![1.0f32, 1.0, 1.0, 1.0], [1, 4, 1, 1]),
            &device,
        );
        let config = BoxDecodeConfig::new(BoxDistanceEncoding::Direct);
        assert_eq!(config.distances.channels(), 4);
        let corners = try_decode_boxes(&[fine, coarse], &[[8, 8], [16, 16]], &config).unwrap();
        // Centres: (4, 4) and (12, 4) at stride 8; (8, 8) at stride 16.
        assert_eq!(
            tensor_to_vec_as::<f32, _>(&corners),
            vec![
                4.0 - 8.0,
                12.0 - 16.0,
                8.0 - 16.0, // x1
                4.0 - 4.0,
                4.0 - 2.0,
                8.0 - 16.0, // y1
                4.0 + 8.0,
                12.0 + 160.0,
                8.0 + 16.0, // x2
                4.0 + 24.0,
                4.0 + 0.0,
                8.0 + 16.0, // y2
            ]
        );
    }

    /// Maps of the wrong channels or of another batch, no maps, a stride
    /// count other than the maps', and invalid configs are refused.
    #[test]
    fn test_decode_refusals() {
        let device = cpu_device();
        let config = BoxDecodeConfig::new(BoxDistanceEncoding::Binned(16));
        let refused = |field: &'static str| {
            ErrorMatcher::constraint().constraint_on("try_decode_boxes", field)
        };
        let map = Tensor::<4>::zeros([1, 63, 2, 2], &device);
        refused("box_maps[0]")
            .message_contains("channels (63) must be == the encoding's (64)")
            .assert_err(&try_decode_boxes(&[map], &[[8, 8]], &config));
        let maps = [
            Tensor::<4>::zeros([2, 64, 2, 2], &device),
            Tensor::<4>::zeros([1, 64, 1, 1], &device),
        ];
        refused("box_maps[1]")
            .message_contains("batch (1) must be == box_maps[0]'s (2)")
            .assert_err(&try_decode_boxes(&maps, &[[8, 8], [16, 16]], &config));
        ErrorMatcher::constraint()
            .constraint_on("try_grid_points", "strides")
            .assert_err(&try_decode_boxes(&maps[..1], &[], &config));
        refused("box_maps").assert_err(&try_decode_boxes(&[], &[], &config));
        assert!(
            BoxDecodeConfig::new(BoxDistanceEncoding::Binned(0))
                .try_validate()
                .is_err()
        );
        assert!(config.with_grid_offset(1.5).try_validate().is_err());
    }
}

/// The decode held to the reference's, on the seeded toy detector
/// `validation/tools/agpl/gen_yolo_det_toy_fixtures.py` writes.
#[cfg(all(test, feature = "store"))]
mod reference_tests {
    use burn::tensor::activation::sigmoid;
    use serial_test::serial;

    use super::*;
    use crate::support::testing::{
        ToyFixture,
        assert_io_close,
        guarded_performance_device,
        testdata,
    };

    /// The toy detector's raw maps (levels `8x12`, `4x6`, `2x3` at strides 8,
    /// 16, 32; 16 bins; 10 classes) decode to the reference's predictions:
    /// boxes as centre and size, class scores after a sigmoid.
    #[test]
    #[serial]
    fn test_decode_is_the_references() {
        let (device, _memory) = guarded_performance_device();
        let fixture = ToyFixture::load(testdata!("yolo/toy_v8_det.safetensors"), &device);
        let maps = |key: &str| -> Vec<Tensor<4>> {
            (0..3).map(|i| fixture.io(&format!("{key}_{i}"))).collect()
        };
        let strides = [[8, 8], [16, 16], [32, 32]];
        let boxes = try_decode_boxes(
            &maps("box"),
            &strides,
            &BoxDecodeConfig::new(BoxDistanceEncoding::Binned(16)),
        )
        .unwrap();
        let xy1 = boxes.clone().narrow(1, 0, 2);
        let xy2 = boxes.narrow(1, 2, 2);
        let centre_size = Tensor::cat(vec![(xy1.clone() + xy2.clone()) / 2.0, xy2 - xy1], 1);
        let scores = sigmoid(flatten_levels(&maps("class")));

        let decoded: Tensor<3> = fixture.io("decoded");
        assert_io_close("boxes", centre_size, decoded.clone().narrow(1, 0, 4));
        assert_io_close("scores", scores, decoded.narrow(1, 4, 10));
    }
}
