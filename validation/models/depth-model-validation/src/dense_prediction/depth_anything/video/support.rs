pub use validation_support::photos::CLIP;
use validation_support::photos::{
    PhotoFixtureLayout,
    SafetensorsFixture,
};

pub use crate::map_checks::{
    GRID,
    grid,
};

/// The `test => "row"` pairs of [`ROWS`]: `video_depth_anything_rows!(check)`
/// writes a test of each row ([`validation_support::row_tests!`]).
#[macro_export]
macro_rules! video_depth_anything_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            video_depth_anything_small => "depth-anything/video-depth-anything-small",
            video_depth_anything_base => "depth-anything/video-depth-anything-base",
            video_depth_anything_large => "depth-anything/video-depth-anything-large",
            metric_video_depth_anything_small =>
                "depth-anything/metric-video-depth-anything-small",
            metric_video_depth_anything_base =>
                "depth-anything/metric-video-depth-anything-base",
            metric_video_depth_anything_large =>
                "depth-anything/metric-video-depth-anything-large",
        );
    };
}
video_depth_anything_rows!(
    /// The rows with committed fixtures, by bunsen's row name.
    pub const ROWS
);

/// Where the rows' fixtures and the reference's inputs are, and what makes
/// them: the family's directory and the depth crate's plan, the clip's
/// generator.
pub const FIXTURES: PhotoFixtureLayout = PhotoFixtureLayout {
    generator: "validation/tools/gen_vda_fixtures.py",
    ..super::super::FIXTURES
};

/// Where the rows' stream fixtures are: the family's directory's `stream/`,
/// a fixture per row under its segment, made by the same generator.
pub const STREAM_FIXTURES: PhotoFixtureLayout = FIXTURES.in_testdata(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/testdata/dense_prediction/depth_anything/stream"
));

/// The frames of the model check's window: the model's window (upstream's
/// `INFER_LEN`), the clip's first.
pub const WINDOW: usize = 32;

/// Upstream's streaming `gap`: past it, a frame attends to the frame this
/// many before it.
pub const STREAM_GAP: usize = 41;

/// The side of the grid of blocks the fixture averages each frame's map
/// over, in the model check.
pub const BLOCKS: usize = 8;

/// The mean of each of a `BLOCKS x BLOCKS` grid of blocks of a `[height,
/// width]` map (row-major `values`), row-major: block `(i, j)` covers rows
/// `floor(i h / 8)` to `ceil((i + 1) h / 8)` and the columns likewise, as
/// torch's `adaptive_avg_pool2d` takes them (the fixture's).
pub fn block_means(
    values: &[f32],
    [h, w]: [usize; 2],
) -> Vec<f32> {
    assert_eq!(values.len(), h * w);
    let span = |i: usize, n: usize| (i * n / BLOCKS)..(((i + 1) * n).div_ceil(BLOCKS));
    let mut means = Vec::with_capacity(BLOCKS * BLOCKS);
    for i in 0..BLOCKS {
        for j in 0..BLOCKS {
            let (rows, cols) = (span(i, h), span(j, w));
            let count = rows.len() * cols.len();
            let sum: f64 = rows
                .flat_map(|y| cols.clone().map(move |x| (y, x)))
                .map(|(y, x)| f64::from(values[y * w + x]))
                .sum();
            means.push((sum / count as f64) as f32);
        }
    }
    means
}

/// A row's committed fixture: the reference's answers in both checks.
#[derive(Debug, Clone)]
pub struct VideoFixture {
    /// The key of the inputs the model check's answers are of.
    pub input_key: String,
    /// The SHA-256 of the reference's window input
    /// (`[WINDOW, 3, height, width]` float32).
    pub input_sha256: String,
    /// The window input's `[height, width]`.
    pub input_hw: [usize; 2],
    /// Each of the clip's frames' pixels' SHA-256, as the reference read
    /// them (`validation_support::photos::frame_sha256`).
    pub frame_sha256: Vec<String>,
    /// The frames' `[height, width]`: the clip's.
    pub frame_hw: [usize; 2],
    /// Upstream's encoder (`vits`, `vitb` or `vitl`).
    pub encoder: String,
    /// Whether the row is upstream's metric model (`metric=True`): its
    /// windows not aligned.
    pub metric: bool,
    /// The model check: each window frame's map's mean, standard deviation,
    /// least and greatest value.
    pub window_stats: Vec<[f32; 4]>,
    /// The model check: each window frame's map's [`block_means`],
    /// frame-major.
    pub window_blocks: Vec<f32>,
    /// The video check: each frame's depth map's mean, least and greatest
    /// value.
    pub video_stats: Vec<[f32; 3]>,
    /// The video check: each frame's depth map at the [`grid`]'s pixels,
    /// frame-major, then row-major.
    pub video_samples: Vec<f32>,
}

impl VideoFixture {
    /// The greatest value of the model check's maps.
    pub fn window_peak(&self) -> f32 {
        self.window_stats
            .iter()
            .map(|s| s[3])
            .fold(f32::MIN, f32::max)
    }

    /// The greatest value of the video check's depth maps.
    pub fn video_peak(&self) -> f32 {
        self.video_stats
            .iter()
            .map(|s| s[2])
            .fold(f32::MIN, f32::max)
    }
}

/// Reads a row's committed fixture.
///
/// # Panics
/// When it is missing or malformed, or is not of [`CLIP`].
pub fn read_fixture(row: &str) -> VideoFixture {
    let file = SafetensorsFixture::open(FIXTURES.fixture_path(row));
    file.assert_row(row);
    let path = file.path().display().to_string();
    let blocks: usize = file.metadata("blocks");
    let grid_side: usize = file.metadata("grid");
    let window: usize = file.metadata("window");
    assert_eq!(
        (blocks, grid_side, window),
        (BLOCKS, GRID, WINDOW),
        "{path}"
    );
    let clip: serde_json::Value = file.metadata("clip");
    assert_eq!(clip["sha256"], CLIP.sha256, "{path}: the clip");
    let rows_of = |name: &str, n: usize| -> Vec<Vec<f32>> {
        let (values, shape) = file.f32(name);
        assert_eq!(shape[1..], [n], "{path}: {name}");
        values.chunks_exact(n).map(<[f32]>::to_vec).collect()
    };
    VideoFixture {
        input_key: file.metadata("input_key"),
        input_sha256: file.metadata("input_sha256"),
        input_hw: file.metadata("input_hw"),
        frame_sha256: file.metadata("frame_sha256"),
        frame_hw: file.metadata("frame_hw"),
        encoder: file.metadata("encoder"),
        metric: file.metadata("metric"),
        window_stats: rows_of("window_stats", 4)
            .into_iter()
            .map(|s| s.try_into().expect("4 statistics"))
            .collect(),
        window_blocks: file.f32("window_blocks").0,
        video_stats: rows_of("video_stats", 3)
            .into_iter()
            .map(|s| s.try_into().expect("3 statistics"))
            .collect(),
        video_samples: file.f32("video_samples").0,
    }
}

/// A row's committed stream fixture: upstream's streaming mode's answers on
/// the clip.
#[derive(Debug, Clone)]
pub struct StreamFixture {
    /// Each of the clip's frames' pixels' SHA-256, as the reference read
    /// them.
    pub frame_sha256: Vec<String>,
    /// The frames' `[height, width]`: the clip's.
    pub frame_hw: [usize; 2],
    /// The model's input's `[height, width]`.
    pub input_hw: [usize; 2],
    /// Upstream's encoder (`vits`, `vitb` or `vitl`).
    pub encoder: String,
    /// Whether the row is upstream's metric model.
    pub metric: bool,
    /// Each frame's depth map's mean, least and greatest value.
    pub stream_stats: Vec<[f32; 3]>,
    /// Each frame's depth map at the [`grid`]'s pixels, frame-major, then
    /// row-major.
    pub stream_samples: Vec<f32>,
}

impl StreamFixture {
    /// The greatest value of the stream's depth maps.
    pub fn stream_peak(&self) -> f32 {
        self.stream_stats
            .iter()
            .map(|s| s[2])
            .fold(f32::MIN, f32::max)
    }
}

/// Reads a row's committed stream fixture.
///
/// # Panics
/// When it is missing or malformed, or is not of [`CLIP`], upstream's
/// window and gap.
pub fn read_stream_fixture(row: &str) -> StreamFixture {
    let file = SafetensorsFixture::open(STREAM_FIXTURES.fixture_path(row));
    file.assert_row(row);
    let path = file.path().display().to_string();
    let grid_side: usize = file.metadata("grid");
    let window: usize = file.metadata("window");
    let gap: usize = file.metadata("gap");
    assert_eq!(
        (grid_side, window, gap),
        (GRID, WINDOW, STREAM_GAP),
        "{path}"
    );
    let clip: serde_json::Value = file.metadata("clip");
    assert_eq!(clip["sha256"], CLIP.sha256, "{path}: the clip");
    let (stats, shape) = file.f32("stream_stats");
    assert_eq!(shape[1..], [3], "{path}: stream_stats");
    StreamFixture {
        frame_sha256: file.metadata("frame_sha256"),
        frame_hw: file.metadata("frame_hw"),
        input_hw: file.metadata("input_hw"),
        encoder: file.metadata("encoder"),
        metric: file.metadata("metric"),
        stream_stats: stats.as_chunks::<3>().0.to_vec(),
        stream_samples: file.f32("stream_samples").0,
    }
}

#[cfg(test)]
mod tests {
    use bunsen::kits::images::support::{
        frames::FfmpegFrames,
        transform::ImageFitRule,
    };
    use validation_support::{
        photos::CheckedFrames,
        segment,
    };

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

    /// The committed clip decoded by `ffmpeg` through bunsen's frame source
    /// is the fixtures' frames, pixel for pixel: each frame's SHA-256 the
    /// fixture's (every row's fixture has the same frames). Skipped, saying
    /// so, without an `ffmpeg` on the `PATH`.
    #[test]
    fn test_ffmpeg_frames_are_the_fixtures() {
        let version = match FfmpegFrames::try_ffmpeg_version() {
            Ok(version) => version,
            Err(e) => {
                eprintln!("test_ffmpeg_frames_are_the_fixtures: skipped: {e}");
                return;
            }
        };
        let fixture = read_fixture(ROWS[0]);
        let frames = FfmpegFrames::try_open_file(CLIP.path()).unwrap_or_else(|e| panic!("{e:#}"));
        let mut checked = CheckedFrames::new(frames, fixture.frame_sha256, version);
        for frame in checked.by_ref() {
            frame.unwrap_or_else(|e| panic!("{e:#}"));
        }
        assert_eq!(checked.frames_read(), CLIP.frames);
    }

    /// Every row has its fixture, readable, of the clip: its 50 frames at the
    /// clip's size, the window input the clip's frames fitted with each side
    /// at least 518 and a multiple of 14, the model check's 32 frames and
    /// the video check's 50, every map value non-negative (a `ReLU` head) and
    /// the statistics in order; a metric row's encoder its name's.
    #[test]
    fn test_fixture_integrity() {
        for row in ROWS {
            let f = read_fixture(row);
            assert_eq!(f.frame_hw, [CLIP.height, CLIP.width], "{row}");
            assert_eq!(f.frame_sha256.len(), CLIP.frames, "{row}");
            assert!(f.frame_sha256.iter().all(|d| d.len() == 64), "{row}");
            assert_eq!(f.input_sha256.len(), 64, "{row}");
            assert_eq!(
                f.input_hw,
                ImageFitRule::LowerBound.fit(f.frame_hw, [518, 518], 14),
                "{row}"
            );
            assert_eq!(f.metric, row.contains("/metric-"), "{row}");
            let encoder = ["small", "base", "large"]
                .iter()
                .position(|s| row.ends_with(s))
                .map(|i| ["vits", "vitb", "vitl"][i]);
            assert_eq!(Some(f.encoder.as_str()), encoder, "{row}");
            assert_eq!(f.window_stats.len(), WINDOW, "{row}");
            assert_eq!(f.window_blocks.len(), WINDOW * BLOCKS * BLOCKS, "{row}");
            assert_eq!(f.video_stats.len(), CLIP.frames, "{row}");
            assert_eq!(f.video_samples.len(), CLIP.frames * GRID * GRID, "{row}");
            for (i, &[mean, std, low, high]) in f.window_stats.iter().enumerate() {
                assert!(
                    0.0 <= low && low <= mean && mean <= high && 0.0 < std,
                    "{row} window frame {i}"
                );
            }
            for (i, &[mean, low, high]) in f.video_stats.iter().enumerate() {
                assert!(0.0 <= low && low <= mean && mean <= high, "{row} frame {i}");
                let samples = &f.video_samples[i * GRID * GRID..(i + 1) * GRID * GRID];
                assert!(
                    samples.iter().all(|&v| low <= v && v <= high),
                    "{row} frame {i}: the samples"
                );
            }
        }
    }

    /// Every row has its stream fixture, of the clip and of the row's own
    /// fixture's frames, input size, encoder and head: a map per frame,
    /// every value non-negative and the statistics in order.
    #[test]
    fn test_stream_fixture_integrity() {
        for row in ROWS {
            let f = read_stream_fixture(row);
            let video = read_fixture(row);
            assert_eq!(f.frame_sha256, video.frame_sha256, "{row}");
            assert_eq!(
                (f.frame_hw, f.input_hw),
                (video.frame_hw, video.input_hw),
                "{row}"
            );
            assert_eq!(
                (&f.encoder, f.metric),
                (&video.encoder, video.metric),
                "{row}"
            );
            assert_eq!(f.stream_stats.len(), CLIP.frames, "{row}");
            assert_eq!(f.stream_samples.len(), CLIP.frames * GRID * GRID, "{row}");
            for (i, &[mean, low, high]) in f.stream_stats.iter().enumerate() {
                assert!(0.0 <= low && low <= mean && mean <= high, "{row} frame {i}");
                let samples = &f.stream_samples[i * GRID * GRID..(i + 1) * GRID * GRID];
                assert!(
                    samples.iter().all(|&v| low <= v && v <= high),
                    "{row} frame {i}: the samples"
                );
            }
        }
    }

    /// Block means take torch's adaptive spans: overlapping where the side
    /// does not divide.
    #[test]
    fn test_block_means() {
        let [h, w] = [9, 16];
        let values: Vec<f32> = (0..h * w).map(|i| i as f32).collect();
        let means = block_means(&values, [h, w]);
        assert_eq!(means.len(), BLOCKS * BLOCKS);
        // Block (0, 0): rows 0..2, columns 0..2.
        assert_eq!(means[0], (0.0 + 1.0 + 16.0 + 17.0) / 4.0);
        // Block (7, 7): rows 7..9, columns 14..16.
        let last = [7 * 16 + 14, 7 * 16 + 15, 8 * 16 + 14, 8 * 16 + 15];
        assert_eq!(
            means[BLOCKS * BLOCKS - 1],
            last.iter().sum::<usize>() as f32 / 4.0
        );
    }

    /// The rows' segments are distinct from each other and the crate's other
    /// rows'.
    #[test]
    fn test_segments_are_distinct() {
        let mut segments: Vec<_> = crate::ROWS.iter().map(|r| segment(r)).collect();
        segments.sort();
        segments.dedup();
        assert_eq!(segments.len(), crate::ROWS.len());
    }
}
