pub use validation_support::photos::PHOTOS;
pub(crate) use validation_support::photos::{
    PhotoFixtureLayout,
    PhotoHeader,
    SafetensorsFixture,
    read_photo_headers,
};

pub use crate::map_checks::{
    GRID,
    grid,
};

/// The `test => "row"` pairs of [`ROWS`]: `depth_anything_rows!(check)`
/// writes a test of each row ([`validation_support::row_tests!`]).
#[macro_export]
macro_rules! depth_anything_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            depth_anything_v2_small => "depth-anything/depth-anything-v2-small",
            depth_anything_v2_base => "depth-anything/depth-anything-v2-base",
            depth_anything_v2_large => "depth-anything/depth-anything-v2-large",
            depth_anything_v2_metric_indoor_small =>
                "depth-anything/depth-anything-v2-metric-indoor-small",
            depth_anything_v2_metric_indoor_base =>
                "depth-anything/depth-anything-v2-metric-indoor-base",
            depth_anything_v2_metric_indoor_large =>
                "depth-anything/depth-anything-v2-metric-indoor-large",
            depth_anything_v2_metric_outdoor_small =>
                "depth-anything/depth-anything-v2-metric-outdoor-small",
            depth_anything_v2_metric_outdoor_base =>
                "depth-anything/depth-anything-v2-metric-outdoor-base",
            depth_anything_v2_metric_outdoor_large =>
                "depth-anything/depth-anything-v2-metric-outdoor-large",
        );
    };
}
depth_anything_rows!(
    /// The rows with committed fixtures, by bunsen's row name.
    pub const ROWS
);

/// Where the family's fixtures and the reference's inputs are, and what
/// makes them.
pub const FIXTURES: PhotoFixtureLayout = PhotoFixtureLayout {
    testdata: concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/testdata/dense_prediction/depth_anything"
    ),
    area: "depth",
    plan_bin: "depth-fixture-plan",
    generator: "validation/tools/gen_depth_anything_fixtures.py",
};

/// The side of the blocks the fixture averages the model's map over: the
/// patch, which divides every side of an input.
pub const POOL: usize = 14;

/// One photo's part of a row's fixture: the reference's answers on it.
#[derive(Debug, Clone)]
pub struct PhotoFixture {
    /// The photo, its size and the reference's input of it.
    pub header: PhotoHeader,
    /// The reference's map's `[height, width]`: the input's.
    pub map_hw: [usize; 2],
    /// The model's map's mean, standard deviation, least and greatest
    /// value.
    pub map_stats: [f32; 4],
    /// The model's map averaged over [`POOL`]-sided blocks, row-major.
    pub map_pooled: Vec<f32>,
    /// The source's depth map's mean, least and greatest value.
    pub source_stats: [f32; 3],
    /// The source's depth map at the [`grid`]'s pixels, row-major.
    pub source_samples: Vec<f32>,
}

impl AsRef<PhotoHeader> for PhotoFixture {
    fn as_ref(&self) -> &PhotoHeader {
        &self.header
    }
}

/// A row's committed fixture: its `config.json`'s facts and each photo's
/// answers.
#[derive(Debug, Clone)]
pub struct RowFixture {
    /// The key of the inputs the answers are of.
    pub input_key: String,
    /// The encoder layers the neck reads (`out_indices`: 1-based).
    pub out_indices: Vec<usize>,
    /// The encoder's patch side.
    pub patch_size: usize,
    /// The neck's widths.
    pub neck_hidden_sizes: Vec<usize>,
    /// The fusion's width.
    pub fusion_hidden_size: usize,
    /// The head's kind: `relative` or `metric`.
    pub depth_estimation_type: String,
    /// Each photo's answers, in [`PHOTOS`]' order.
    pub photos: Vec<PhotoFixture>,
}

/// Reads a row's committed fixture.
///
/// # Panics
/// When it is missing or malformed, or its photos are not [`PHOTOS`].
pub fn read_fixture(row: &str) -> RowFixture {
    use std::collections::BTreeMap;

    let file = SafetensorsFixture::open(FIXTURES.fixture_path(row));
    file.assert_row(row);
    let pool: usize = file.metadata("pool");
    let grid_side: usize = file.metadata("grid");
    assert_eq!((pool, grid_side), (POOL, GRID), "{}", file.path().display());
    let map_hw: BTreeMap<String, [usize; 2]> = file.metadata("map_hw");
    let photos = read_photo_headers(&file)
        .into_iter()
        .map(|header| {
            let s = &header.stem;
            let tensor = |name: &str| file.f32(&format!("{name}_{s}")).0;
            PhotoFixture {
                map_hw: map_hw[s],
                map_stats: tensor("map_stats").try_into().expect("4 map statistics"),
                map_pooled: tensor("map_pooled"),
                source_stats: tensor("source_stats")
                    .try_into()
                    .expect("3 source statistics"),
                source_samples: tensor("source_samples"),
                header,
            }
        })
        .collect();
    RowFixture {
        input_key: file.metadata("input_key"),
        out_indices: file.metadata("out_indices"),
        patch_size: file.metadata("patch_size"),
        neck_hidden_sizes: file.metadata("neck_hidden_sizes"),
        fusion_hidden_size: file.metadata("fusion_hidden_size"),
        depth_estimation_type: file.metadata("depth_estimation_type"),
        photos,
    }
}

pub use validation_support::weights_cache;

/// `row`'s build, resolved through the Depth Anything kit's factory.
#[cfg(feature = "checkpoints")]
pub fn resolve_row(
    row: &str,
    cache: &bunsen::data::resources::ResourceCache,
) -> bunsen::data::builds::BuildRef {
    bunsen::kits::images::depth::depth_anything::pretrained::default_depth_anything_factory()
        .resolve(row, cache)
        .unwrap_or_else(|e| panic!("resolve {row}: {e:#}"))
        .model
}

/// `row`'s model, its weights loaded under `policy`, and its card.
#[cfg(feature = "checkpoints")]
pub fn load_row(
    row: &str,
    cache: &bunsen::data::resources::ResourceCache,
    device: &burn::tensor::Device,
    policy: bunsen::data::formats::LoadPolicy,
) -> std::sync::Arc<
    bunsen::kits::images::support::card::ImageModelConstruct<
        bunsen::blocks::images::models::dense_prediction::DensePredictionModel,
    >,
> {
    bunsen::kits::images::depth::depth_anything::pretrained::default_depth_anything_factory()
        .load_construct(row, cache, device, policy)
        .unwrap_or_else(|e| panic!("load {row}: {e:#}"))
}

#[cfg(test)]
mod tests {
    use bunsen::kits::images::support::transform::ImageFitRule;
    use validation_support::segment;

    use super::*;

    /// Every row is a catalog row of the Depth Anything kit.
    #[test]
    fn test_every_row_is_a_catalog_row() {
        let factory =
            bunsen::kits::images::depth::depth_anything::pretrained::default_depth_anything_factory(
            );
        for row in ROWS {
            let (provider, _) = factory
                .lookup(row)
                .unwrap_or_else(|e| panic!("{row}: {e:#}"));
            assert_eq!(provider, "catalog", "{row}");
        }
    }

    /// Every row has its fixture, readable, over every photo: the input
    /// the photo fitted to 518 at a multiple of 14 (the scale nearer 1),
    /// the map at the input's size, its block averages and the source's grid
    /// of pixels, every map value non-negative (a relative head's `ReLU`) or
    /// positive (a metric head's sigmoid, times its largest depth), and the
    /// statistics in order. Each row's kind is its name's.
    #[test]
    fn test_fixture_integrity() {
        for row in ROWS {
            let fixture = read_fixture(row);
            assert_eq!(fixture.patch_size, POOL, "{row}");
            assert_eq!(fixture.out_indices.len(), 4, "{row}");
            assert_eq!(fixture.neck_hidden_sizes.len(), 4, "{row}");
            let kind = if row.contains("-metric-") {
                "metric"
            } else {
                "relative"
            };
            assert_eq!(fixture.depth_estimation_type, kind, "{row}");
            for photo in &fixture.photos {
                let what = format!("{row} {}", photo.header.stem);
                assert_eq!(photo.header.input_sha256.len(), 64, "{what}");
                assert_eq!(
                    photo.header.input_hw,
                    ImageFitRule::Nearest.fit(photo.header.source_hw, [518, 518], 14),
                    "{what}"
                );
                assert_eq!(photo.map_hw, photo.header.input_hw, "{what}");
                let [h, w] = photo.map_hw;
                assert_eq!(photo.map_pooled.len(), (h / POOL) * (w / POOL), "{what}");
                assert_eq!(photo.source_samples.len(), GRID * GRID, "{what}");
                let [mean, std, low, high] = photo.map_stats;
                assert!(
                    0.0 <= low && low <= mean && mean <= high && 0.0 < std,
                    "{what}: the map"
                );
                if kind == "metric" {
                    assert!(0.0 < low, "{what}: a metric map is positive");
                }
                let [mean, low, high] = photo.source_stats;
                assert!(low <= mean && mean <= high, "{what}: the source");
                assert!(
                    photo.source_samples.iter().all(|&v| low <= v && v <= high),
                    "{what}: the samples"
                );
            }
        }
    }

    /// Segments are distinct, as `cargo validate` needs them; the family's
    /// and the crate's other family's too.
    #[test]
    fn test_segments_are_distinct() {
        let mut segments: Vec<_> = crate::ROWS.iter().map(|r| segment(r)).collect();
        segments.sort();
        segments.dedup();
        assert_eq!(segments.len(), crate::ROWS.len());
    }
}
