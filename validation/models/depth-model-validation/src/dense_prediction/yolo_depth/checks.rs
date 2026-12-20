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
            card::{
                DepthKind,
                ImageModelCard,
            },
            dense::ImageDensePredictor,
            transform::ImageCropMode,
        },
    },
    ops::images::source_maps::SourceMapResize,
    public::num_rational::Ratio,
    support::testing::{
        NamedBound,
        NamedTolerance,
        TestBackend,
        tensor_to_vec_as,
    },
};
use burn::{
    Tensor,
    tensor::{
        DType,
        module::avg_pool2d,
        ops::AvgPoolOptions,
    },
};
use validation_support::photos::{
    Comparison,
    PreprocessBounds,
    compare,
    input_key,
};

use crate::dense_prediction::yolo_depth::{
    GRID,
    POOL,
    PhotoFixture,
    RowFixture,
    grid,
};

/// The tolerances of one precision, each relative: `|bunsen - reference|
/// <= relative * |reference|` ([`compare`]).
#[derive(Debug, Clone, Copy)]
pub struct Tolerances {
    /// The model's map: its statistics and its block averages.
    pub map: NamedTolerance,
    /// The source's depth map: its statistics and its grid of pixels.
    pub source: NamedTolerance,
}

/// float32, on wgpu (and every backend but CUDA), with CUDA's values as
/// overrides: CUDA's TF32 matmuls round to a 10-bit mantissa (the rows'
/// attention runs through them). The relative error is largest where a depth
/// is least: the worst rows are a near scene's.
///
/// Their worst measurements on each backend and dtype are in the tolerance
/// ledger, `validation/tolerances.yml` (`depth` / `depth map`, `depth source
/// map`).
pub const F32: Tolerances = Tolerances {
    map: NamedTolerance::new("depth map", 2e-4, 0.0).on_backend(TestBackend::Cuda, 1.5e-3, 0.0),
    source: NamedTolerance::new("depth source map", 2e-4, 0.0).on_backend(
        TestBackend::Cuda,
        1.5e-3,
        0.0,
    ),
};

/// How far bunsen's own preprocessing may be from the reference's input:
/// the mean over every value, and the largest, in `[0, 1]` units. The two
/// decode the JPEG with different libraries (`image` and `OpenCV`'s `libjpeg`)
/// and resize in different arithmetic (float and `OpenCV`'s fixed point).
/// The bounds are the f32 `5e-3` and `0.025`, widened, as the gap is f32;
/// every input is the reference's size. One bound on every backend: the gap
/// is the decode's and the resize's.
///
/// Their worst measurements on each backend and dtype are in the tolerance
/// ledger, `validation/tolerances.yml` (`depth` / `depth preprocess mean`,
/// `depth preprocess max`).
pub const PREPROCESS: PreprocessBounds = PreprocessBounds {
    mean: NamedBound::new("depth preprocess mean", 5e-3_f32 as f64),
    max: NamedBound::new("depth preprocess max", 0.025_f32 as f64),
};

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
    let depth = card.depth();
    let device = input.device();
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
        tensor_to_vec_as::<f32, _>(&map.clone().mean())[0],
        tensor_to_vec_as::<f32, _>(&map.clone().log().mean())[0].exp(),
        tensor_to_vec_as::<f32, _>(&map.clone().min())[0],
        tensor_to_vec_as::<f32, _>(&map.clone().max())[0],
    ];
    let [mean, mean_log, least, greatest] = photo.map_stats;
    let expected = [mean, mean_log.exp(), least, greatest];
    let pooled = tensor_to_vec_as::<f32, _>(&avg_pool2d(
        map,
        AvgPoolOptions::new([POOL, POOL]).with_stride([POOL, POOL]),
    ));
    let (map_account, map_worst, misses) = worse(
        compare(&stats, &expected, &tol.map, &device),
        &["mean", "geometric mean", "least", "greatest"],
        compare(&pooled, &photo.map_pooled, &tol.map, &device),
        "block",
    );
    assert_eq!(misses, 0, "{what}: the map out, worst its {map_account}");

    let geometry = card
        .transform
        .try_geometry(photo.header.source_hw)
        .expect("the photo's geometry");
    assert_eq!(
        geometry.input, photo.header.input_hw,
        "{what}: the input's size"
    );
    let [ours] = try_estimate_depth(model, card, input, &[geometry])
        .expect("estimate depth")
        .try_into()
        .expect("one map");
    assert_eq!(
        ours.size(),
        photo.header.source_hw,
        "{what}: the map's size"
    );
    let [low, high] = ours.range().expect("a depth");
    let stats = [ours.mean().expect("a depth") as f32, low, high];
    let [rows, cols] = photo.header.source_hw.map(grid);
    let samples: Vec<f32> = rows
        .iter()
        .flat_map(|&y| cols.iter().map(move |&x| (y, x)))
        .map(|(y, x)| ours.get(y, x))
        .collect();
    assert_eq!(samples.len(), GRID * GRID);
    let (source_account, source_worst, misses) = worse(
        compare(&stats, &photo.source_stats, &tol.source, &device),
        &["mean", "least", "greatest"],
        compare(&samples, &photo.source_samples, &tol.source, &device),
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
    let depth = card.depth();
    assert_eq!(depth.kind, DepthKind::Metric, "{row}: metric depth");
    assert_eq!(
        depth.resize,
        SourceMapResize::bilinear(true),
        "{row}: corner-aligned bilinear resizes"
    );
    assert_eq!(
        model
            .dense_set_strides(&depth.depth_set)
            .expect("the depth set's strides"),
        vec![[Ratio::from(4); 2]],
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
    let Some(MapStep2d::ExpAffine(output)) = head.stages.last().and_then(|s| s.refine.steps.last())
    else {
        panic!("{row}: the head ends in its calibrated exp");
    };
    let calibration = [
        tensor_to_vec_as::<f32, _>(&output.scale.val())[0] as f64,
        tensor_to_vec_as::<f32, _>(&output.shift.val())[0] as f64,
    ];
    assert_eq!(
        calibration, fixture.calibration,
        "{row}: the release file's calibration"
    );
}
