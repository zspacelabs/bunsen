//! The checks every Depth Anything test shares: a photo's map and depth map
//! against its fixture, the card against the reference's facts, and the
//! tolerances.

use bunsen::{
    kits::images::{
        depth::driver::try_estimate_depth,
        support::{
            card::{
                DepthKind,
                ImageModelCard,
            },
            dense::ImageDensePredictor,
            transform::{
                ImageCropMode,
                ImageFitRule,
            },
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
    PreprocessBounds,
    compare,
    input_key,
};

use crate::{
    dense_prediction::depth_anything::{
        GRID,
        POOL,
        PhotoFixture,
        RowFixture,
        grid,
    },
    map_checks::worse,
};

/// The tolerances of one precision and head kind, each absolute in units of
/// the reference map's greatest value: `|bunsen - reference| / peak <=
/// tolerance` ([`compare`] of both sides over the peak). A relative inverse
/// depth has no unit, and its far pixels are near 0, where a relative bound
/// has no scale. A metric depth is in metres, but its rounding grows with
/// the photo's depths (a sigmoid's error at a small output is relative to
/// it): over the peak, the metric rows' worst errors span 13x across rows
/// and photos, in metres 100x (`1.8e-6` to `1.8e-4` on wgpu), so the peak is
/// their scale too.
#[derive(Debug, Clone, Copy)]
pub struct Tolerances {
    /// The model's map: its statistics and its block averages.
    pub map: NamedTolerance,
    /// The source's depth map: its statistics and its grid of pixels.
    pub source: NamedTolerance,
}

/// float32, on wgpu (and every backend but CUDA), with CUDA's values as
/// overrides: CUDA's TF32 matmuls round to a 10-bit mantissa, and the
/// encoder is all matmuls.
///
/// Their worst measurements on each backend and dtype are in the tolerance
/// ledger, `validation/tolerances.yml`
/// (`depth::dense_prediction::depth_anything` / `depth_anything map`,
/// `depth_anything source map`).
pub const F32: Tolerances = Tolerances {
    map: NamedTolerance::new("depth_anything map", 0.0, 1e-5).on_backend(
        TestBackend::Cuda,
        0.0,
        5e-3,
    ),
    source: NamedTolerance::new("depth_anything source map", 0.0, 3e-5).on_backend(
        TestBackend::Cuda,
        0.0,
        1e-2,
    ),
};

/// [`F32`] for the metric rows, whose map is a sigmoid times the largest
/// depth, in metres. Each is about 2.5-3x its worst measurement. On wgpu,
/// the map's bound is twice the relative rows': one photo (`banana`,
/// Metric-Outdoor-Base) reaches `7.9e-6` (the source map `1.0e-5`), where
/// `transformers`' own float32 run is `3.1e-5` from its float64 one. On
/// CUDA, `1.4e-3` and `1.9e-3`.
///
/// Their worst measurements on each backend and dtype are in the tolerance
/// ledger, `validation/tolerances.yml`
/// (`depth::dense_prediction::depth_anything` / `depth_anything metric map`,
/// `depth_anything metric source map`).
pub const METRIC_F32: Tolerances = Tolerances {
    map: NamedTolerance::new("depth_anything metric map", 0.0, 2e-5).on_backend(
        TestBackend::Cuda,
        0.0,
        4e-3,
    ),
    source: NamedTolerance::new("depth_anything metric source map", 0.0, 3e-5).on_backend(
        TestBackend::Cuda,
        0.0,
        5e-3,
    ),
};

/// The `f32` tolerances of a fixture's head kind (`depth_estimation_type`):
/// [`F32`] for `relative`, [`METRIC_F32`] for `metric`.
///
/// # Panics
/// For any other kind.
pub fn f32_tolerances(fixture: &RowFixture) -> &'static Tolerances {
    match fixture.depth_estimation_type.as_str() {
        "relative" => &F32,
        "metric" => &METRIC_F32,
        other => panic!("a head of kind {other:?}"),
    }
}

/// How far bunsen's own preprocessing may be from the reference's input:
/// the mean over every value, and the largest, in normalized units (the
/// input over the `ImageNet` std, about `4.4` per `[0, 1]` step). The two
/// decode the JPEG with different libraries (`image` and Pillow) and resize
/// in different arithmetic (float, and Pillow's fixed point), each to 8
/// bits, so a pixel may differ by a level (`1 / 255 / 0.225 = 0.017`). One
/// bound on every backend: the gap is the decode's and the resize's.
///
/// Their worst measurements on each backend and dtype are in the tolerance
/// ledger, `validation/tolerances.yml`
/// (`depth::dense_prediction::depth_anything` / `depth_anything preprocess
/// mean`, `depth_anything preprocess max`).
pub const PREPROCESS: PreprocessBounds = PreprocessBounds {
    mean: NamedBound::new("depth_anything preprocess mean", 2e-2_f32 as f64),
    max: NamedBound::new("depth_anything preprocess max", 0.3_f32 as f64),
};

/// The worst differences of one photo's checks, over the peak.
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

/// `values` over `peak`.
fn over(
    values: &[f32],
    peak: f32,
) -> Vec<f32> {
    values.iter().map(|v| v / peak).collect()
}

/// One photo, on the reference's input: the model's map's statistics (its
/// mean, standard deviation, least and greatest value) and block averages,
/// and the source's depth map through the driver, its statistics and grid of
/// pixels, against the fixture, every value over the reference map's
/// greatest.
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
    let peak = photo.map_stats[3];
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
    let mean = map.clone().mean();
    let std = (map.clone() - mean.clone().unsqueeze())
        .square()
        .mean()
        .sqrt();
    let stats = [
        tensor_to_vec_as::<f32, _>(&mean)[0],
        tensor_to_vec_as::<f32, _>(&std)[0],
        tensor_to_vec_as::<f32, _>(&map.clone().min())[0],
        tensor_to_vec_as::<f32, _>(&map.clone().max())[0],
    ];
    let pooled = tensor_to_vec_as::<f32, _>(&avg_pool2d(
        map,
        AvgPoolOptions::new([POOL, POOL]).with_stride([POOL, POOL]),
    ));
    let (map_account, map_worst, misses) = worse(
        compare(
            &over(&stats, peak),
            &over(&photo.map_stats, peak),
            &tol.map,
            &device,
        ),
        &["mean", "standard deviation", "least", "greatest"],
        compare(
            &over(&pooled, peak),
            &over(&photo.map_pooled, peak),
            &tol.map,
            &device,
        ),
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
        compare(
            &over(&stats, peak),
            &over(&photo.source_stats, peak),
            &tol.source,
            &device,
        ),
        &["mean", "least", "greatest"],
        compare(
            &over(&samples, peak),
            &over(&photo.source_samples, peak),
            &tol.source,
            &device,
        ),
        "sample",
    );
    assert_eq!(
        misses, 0,
        "{what}: the depth map out, worst its {source_account}"
    );
    println!("{what}: map {map_account}; depth map {source_account} (over the peak {peak})");
    Worst {
        map: map_worst,
        source: source_worst,
    }
}

/// The card's facts against the reference's, as the fixture records them:
/// relative inverse depth (a `relative` head) or metres (a `metric` one) at
/// the input's stride, resized to the source bicubically (half-pixel), the
/// transform `DPTImageProcessor`'s.
pub fn check_card(
    row: &str,
    model: &dyn ImageDensePredictor,
    card: &ImageModelCard,
    fixture: &RowFixture,
) {
    let depth = card.depth();
    let kind = match fixture.depth_estimation_type.as_str() {
        "relative" => DepthKind::RelativeInverse,
        "metric" => DepthKind::Metric,
        other => panic!("{row}: a head of kind {other:?}"),
    };
    assert_eq!(depth.kind, kind, "{row}: the depth's kind");
    assert_eq!(
        depth.resize,
        SourceMapResize::bicubic(false),
        "{row}: half-pixel bicubic resizes"
    );
    assert_eq!(
        model
            .dense_set_strides(&depth.depth_set)
            .expect("the depth set's strides"),
        vec![[Ratio::from(1); 2]],
        "{row}: the map at the input's size"
    );
    assert_eq!(
        card.transform.crop_mode,
        ImageCropMode::FitMultiple {
            multiple: fixture.patch_size,
            rule: ImageFitRule::Nearest,
        },
        "{row}: the aspect kept, a multiple of the patch, the scale nearer 1"
    );
    assert_eq!(
        input_key(&card.transform),
        fixture.input_key,
        "{row}: the card's transform is the fixture's"
    );
}
