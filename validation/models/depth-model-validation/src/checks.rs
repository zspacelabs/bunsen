//! The checks every depth test shares: a photo's map and depth map against
//! its fixture, the card against the release file's facts, and the
//! tolerances.

use bunsen::{
    blocks::{
        images::models::dense_prediction::{
            DenseHead,
            DensePredictionModel,
        },
        maps::MapStep2d,
    },
    kits::images::{
        depth::driver::try_estimate_depth,
        support::{
            card::ImageModelCard,
            dense::ImageDensePredictor,
            transform::ImageCropMode,
        },
    },
    support::testing::TestBackend,
};
use burn::{
    Tensor,
    tensor::{
        DType,
        Device,
        TensorData,
        module::avg_pool2d,
        ops::AvgPoolOptions,
    },
};

use crate::{
    GRID,
    POOL,
    PhotoFixture,
    RowFixture,
    grid,
    input_key,
    inputs_path,
    read_inputs,
    weights_cache,
};

/// How far a depth may be from the reference's float64 one, relatively:
/// `|bunsen - reference| <= relative * |reference|`.
#[derive(Debug, Clone, Copy)]
pub struct Tolerance {
    /// The relative bound.
    pub relative: f32,
}

impl Tolerance {
    /// Whether `actual` is within the tolerance of `expected`. A NaN never is.
    pub fn holds(
        &self,
        actual: f32,
        expected: f32,
    ) -> bool {
        (actual - expected).abs() <= self.relative * expected.abs()
    }
}

/// The tolerances of one precision.
#[derive(Debug, Clone, Copy)]
pub struct Tolerances {
    /// The model's map: its statistics and its block averages.
    pub map: Tolerance,
    /// The source's depth map: its statistics and its grid of pixels.
    pub source: Tolerance,
}

/// float32, on wgpu (and every backend but CUDA).
///
/// Measured on the rows (2026-12-10, card 1): at most 4.1e-5 relative on the
/// map and 2.9e-5 on the depth map (`yolo26l-depth`'s dog, where its least
/// depth is 0.09 m); every other row at most 2.3e-6. The bound is about five
/// times the largest.
pub const F32: Tolerances = Tolerances {
    map: Tolerance { relative: 2e-4 },
    source: Tolerance { relative: 2e-4 },
};

/// float32 on CUDA, whose TF32 matmuls round to a 10-bit mantissa: the rows'
/// attention runs through them.
///
/// Measured on the rows (2026-12-10, card 1): at most 2.2e-4 relative on the
/// map and 4.1e-4 on the depth map (`yolo26l-depth`). The bound is about four
/// times the largest.
pub const CUDA_F32: Tolerances = Tolerances {
    map: Tolerance { relative: 1.5e-3 },
    source: Tolerance { relative: 1.5e-3 },
};

/// The float32 tolerances of `device`'s backend: [`CUDA_F32`] on CUDA,
/// [`F32`] elsewhere.
pub fn f32_tolerances(device: &Device) -> Tolerances {
    match TestBackend::of(device) {
        TestBackend::Cuda => CUDA_F32,
        _ => F32,
    }
}

/// How far bunsen's own preprocessing may be from the reference's input:
/// the mean over every value, and the largest, in `[0, 1]` units. The two
/// decode the JPEG with different libraries (`image` and `OpenCV`'s `libjpeg`)
/// and resize in different arithmetic (float and `OpenCV`'s fixed point).
///
/// Measured on the photos at 768 (2026-12-10): 1.5e-3 on average on the
/// worst photo, 0.0157 (4 levels of 255) at most; every input the
/// reference's size. The bounds are about three times the mean and six
/// levels.
pub const PREPROCESS: (f32, f32) = (5e-3, 0.025);

/// A tensor's values as `f32`s.
pub fn host<const D: usize>(x: Tensor<D>) -> Vec<f32> {
    x.cast(DType::F32)
        .into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .unwrap()
}

/// How `actual` compares with `expected`, value by value.
#[derive(Debug, Clone, Copy, Default)]
pub struct Comparison {
    /// The worst `|a - e| / |e|` (a NaN's infinite).
    pub worst: f32,
    /// Where the worst is.
    pub at: usize,
    /// The bunsen value there.
    pub actual: f32,
    /// The reference's value there.
    pub expected: f32,
    /// How many are out of the tolerance.
    pub misses: usize,
}

/// `actual` against `expected`, relatively, under `tolerance`.
pub fn compare(
    actual: &[f32],
    expected: &[f32],
    tolerance: Tolerance,
) -> Comparison {
    assert_eq!(actual.len(), expected.len(), "lengths");
    let mut out = Comparison::default();
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        let d = (a - e).abs() / e.abs();
        let d = if d.is_nan() { f32::INFINITY } else { d };
        if d > out.worst || i == 0 {
            (out.worst, out.at, out.actual, out.expected) = (d, i, *a, *e);
        }
        out.misses += usize::from(!tolerance.holds(*a, *e));
    }
    out
}

/// The worse of a check's two comparisons, its statistics (named by
/// `statistics`) and its values (each named `values` and its index): a
/// readable account of it, how far off it is, and the misses of both.
fn worse(
    stats: Comparison,
    statistics: &[&str],
    values: Comparison,
    name: &str,
) -> (String, f32, usize) {
    let (which, c) = if stats.worst >= values.worst {
        (format!("statistic {}", statistics[stats.at]), stats)
    } else {
        (format!("{name} {}", values.at), values)
    };
    (
        format!(
            "{which}: {} against {} ({:.3e} relative)",
            c.actual, c.expected, c.worst
        ),
        c.worst,
        stats.misses + values.misses,
    )
}

/// The worst relative differences of one photo's checks.
#[derive(Debug, Clone, Copy, Default)]
pub struct Worst {
    /// The model's map's statistics and block averages.
    pub map: f32,
    /// The source's depth map's statistics and grid of pixels.
    pub source: f32,
}

impl Worst {
    /// The larger of each.
    pub fn max(
        self,
        other: Self,
    ) -> Self {
        Self {
            map: self.map.max(other.map),
            source: self.source.max(other.source),
        }
    }
}

/// One photo, on the reference's input: the model's map's statistics (its
/// mean, geometric mean, least and greatest value) and block averages, and the
/// source's depth map through the driver, its statistics and grid of pixels,
/// against the fixture.
///
/// # Panics
/// When a check is out of `tol`.
pub fn check_photo(
    what: &str,
    model: &dyn ImageDensePredictor,
    card: &ImageModelCard,
    photo: &PhotoFixture,
    input: Tensor<4>,
    tol: &Tolerances,
) -> Worst {
    let depth = card.depth.as_ref().expect("a depth card");
    let mut dense = model.forward_dense(input.clone());
    let [map]: [Tensor<4>; 1] = dense
        .take(&depth.depth_set)
        .expect("the depth set")
        .maps
        .try_into()
        .expect("one depth map");
    let [_, channels, h, w] = map.dims();
    assert_eq!(
        (channels, [h, w]),
        (1, photo.map_hw),
        "{what}: the map's size"
    );
    let map = map.cast(DType::F32);
    // The mean log is compared as the geometric mean, `exp` of it: a depth,
    // which a relative bound fits (a log near 0 has no relative scale).
    let stats = [
        host(map.clone().mean())[0],
        host(map.clone().log().mean())[0].exp(),
        host(map.clone().min())[0],
        host(map.clone().max())[0],
    ];
    let [mean, mean_log, least, greatest] = photo.map_stats;
    let expected = [mean, mean_log.exp(), least, greatest];
    let pooled = host(avg_pool2d(
        map,
        AvgPoolOptions::new([POOL, POOL]).with_stride([POOL, POOL]),
    ));
    let (map_account, map_worst, misses) = worse(
        compare(&stats, &expected, tol.map),
        &["mean", "geometric mean", "least", "greatest"],
        compare(&pooled, &photo.map_pooled, tol.map),
        "block",
    );
    assert_eq!(misses, 0, "{what}: the map out, worst its {map_account}");

    let geometry = card
        .transform
        .try_geometry(photo.source_hw)
        .expect("the photo's geometry");
    assert_eq!(geometry.input, photo.input_hw, "{what}: the input's size");
    let [ours] = try_estimate_depth(model, card, input, &[geometry])
        .expect("estimate depth")
        .try_into()
        .expect("one map");
    assert_eq!(ours.size, photo.source_hw, "{what}: the map's size");
    let [low, high] = ours.range().expect("a depth");
    let stats = [ours.mean().expect("a depth") as f32, low, high];
    let [rows, cols] = photo.source_hw.map(grid);
    let samples: Vec<f32> = rows
        .iter()
        .flat_map(|&y| cols.iter().map(move |&x| (y, x)))
        .map(|(y, x)| ours.get(y, x))
        .collect();
    assert_eq!(samples.len(), GRID * GRID);
    let (source_account, source_worst, misses) = worse(
        compare(&stats, &photo.source_stats, tol.source),
        &["mean", "least", "greatest"],
        compare(&samples, &photo.source_samples, tol.source),
        "sample",
    );
    assert_eq!(
        misses, 0,
        "{what}: the depth map out, worst its {source_account}"
    );
    println!("{what}: map {map_account}; depth map {source_account}");
    Worst {
        map: map_worst,
        source: source_worst,
    }
}

/// The card's facts, and the loaded calibration, against the release file's,
/// as the fixture records them.
pub fn check_card(
    row: &str,
    model: &DensePredictionModel,
    card: &ImageModelCard,
    fixture: &RowFixture,
) {
    let depth = card.depth.as_ref().expect("a depth card");
    assert!(depth.align_corners, "{row}: corner-aligned resizes");
    assert_eq!(
        model
            .dense_set_strides(&depth.depth_set)
            .expect("the depth set's strides"),
        vec![[4, 4]],
        "{row}: the map's stride"
    );
    assert_eq!(
        card.transform.size, [fixture.predictor.imgsz; 2],
        "{row}: the predictor's size"
    );
    assert!(
        fixture.predictor.scale_fill && card.transform.crop_mode == ImageCropMode::Squash,
        "{row}: the predictor stretches"
    );
    assert_eq!(
        input_key(&card.transform),
        fixture.input_key,
        "{row}: the card's transform is the fixture's"
    );
    let DenseHead::Fused(fused) = &model.heads[0] else {
        panic!("{row}: a fused head");
    };
    let [DenseHead::Map(head)] = fused.heads.as_slice() else {
        panic!("{row}: a fused head over one map head");
    };
    let Some(MapStep2d::ExpAffine(output)) = head.post.as_ref().and_then(|p| p.steps.last()) else {
        panic!("{row}: the head ends in its calibrated exp");
    };
    let calibration = [
        host(output.scale.val())[0] as f64,
        host(output.shift.val())[0] as f64,
    ];
    assert_eq!(
        calibration, fixture.calibration,
        "{row}: the release file's calibration"
    );
}

/// The reference's input of each photo on `device`, checked against the
/// fixture's digests.
pub fn photo_inputs(
    row: &str,
    fixture: &RowFixture,
    device: &Device,
) -> Vec<Tensor<4>> {
    let cache = weights_cache();
    read_inputs(&inputs_path(&cache, &fixture.input_key))
        .into_iter()
        .zip(&fixture.photos)
        .map(|((values, shape, sha), photo)| {
            assert_eq!(
                sha, photo.input_sha256,
                "{row} {}: the local input is the fixture's",
                photo.stem
            );
            assert_eq!([shape[2], shape[3]], photo.input_hw, "{row} {}", photo.stem);
            Tensor::<4>::from_data(TensorData::new(values, shape), device)
        })
        .collect()
}
