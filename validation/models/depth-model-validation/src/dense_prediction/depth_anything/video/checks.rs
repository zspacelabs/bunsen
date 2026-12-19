//! The checks every Video Depth Anything test shares: the model on the
//! reference's window, the clip through the video driver, the card, and the
//! tolerances.

use bunsen::{
    kits::images::{
        depth::driver::{
            DepthMap,
            video::{
                VideoDepthConfig,
                VideoDepthStreamConfig,
                try_estimate_video_depth_frames,
                try_stream_video_depth_frames,
            },
        },
        support::{
            card::{
                DepthKind,
                ImageModelCard,
            },
            dense::ImageDensePredictor,
            frames::{
                ImageFileFrames,
                ImageFrameSource,
            },
            transform::{
                ImageCropMode,
                ImageFitRule,
                ImageInterpolation,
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
        Device,
    },
};
use validation_support::photos::{
    CheckedFrames,
    PreprocessBounds,
    PreprocessGap,
    compare,
    input_key,
};

use super::{
    BLOCKS,
    CLIP,
    FIXTURES,
    GRID,
    StreamFixture,
    VideoFixture,
    WINDOW,
    block_means,
    grid,
};
use crate::map_checks::worse;

/// The tolerances of the three checks, each absolute in units of the
/// reference's greatest value over the check's frames (`|bunsen -
/// reference| / peak <= tolerance`, [`compare`] of both sides over the
/// peak), as the Depth Anything V2 checks take theirs: a relative depth has
/// no unit and its far pixels are near 0; a metric one's rounding grows with
/// the scene's depths.
#[derive(Debug, Clone, Copy)]
pub struct Tolerances {
    /// The model check: each window frame's map's statistics and block
    /// means.
    pub window: NamedTolerance,
    /// The video check: each frame's depth map's statistics and grid of
    /// pixels.
    pub video: NamedTolerance,
    /// The stream check: each streamed frame's depth map's statistics and
    /// grid of pixels.
    pub stream: NamedTolerance,
}

/// float32, on wgpu (and every backend but CUDA), with CUDA's values as
/// overrides: CUDA's TF32 matmuls round to a 10-bit mantissa, and the
/// encoder is all matmuls. Each is about 2.5-3x its worst measurement: on
/// wgpu, the window `8.2e-6` (Video-Depth-Anything-Large) and the video
/// `2.1e-5`, within the reference's own float32 rounding (`5.5e-5` to
/// `8.9e-5` from its float64 window, the fixtures' `f64_agree`); on CUDA,
/// `3.9e-4` and `7.5e-3`. The stream: `2.1e-5` on wgpu
/// (Video-Depth-Anything-Large), `4.2e-3` on CUDA.
///
/// Their worst measurements on each backend and dtype are in the tolerance
/// ledger, `validation/tolerances.yml`
/// (`depth::dense_prediction::depth_anything` / `video_depth_anything
/// window`, `video_depth_anything video`, `video_depth_anything stream`).
pub const F32: Tolerances = Tolerances {
    window: NamedTolerance::new("video_depth_anything window", 0.0, 2.5e-5).on_backend(
        TestBackend::Cuda,
        0.0,
        1.2e-3,
    ),
    video: NamedTolerance::new("video_depth_anything video", 0.0, 6e-5).on_backend(
        TestBackend::Cuda,
        0.0,
        2e-2,
    ),
    stream: NamedTolerance::new("video_depth_anything stream", 0.0, 6e-5).on_backend(
        TestBackend::Cuda,
        0.0,
        1.2e-2,
    ),
};

/// [`F32`] for the metric rows, whose map is in metres, its peak the far
/// scene's (about 640 metres here) and its windows not aligned. Each is about
/// 2.5-3x its worst measurement: on wgpu, the window `3.6e-6` and the video
/// `4.6e-5`; on CUDA, `2.5e-3` and `5.3e-2`, TF32's rounding of a far pixel's
/// depth, which no alignment to the last window pulls back. The stream:
/// `3.0e-5` on wgpu (Metric-Video-Depth-Anything-Base), `2.9e-2` on CUDA
/// (-Small).
///
/// Their worst measurements on each backend and dtype are in the tolerance
/// ledger, `validation/tolerances.yml`
/// (`depth::dense_prediction::depth_anything` / `video_depth_anything metric
/// window`, `video_depth_anything metric video`, `video_depth_anything metric
/// stream`).
pub const METRIC_F32: Tolerances = Tolerances {
    window: NamedTolerance::new("video_depth_anything metric window", 0.0, 1e-5).on_backend(
        TestBackend::Cuda,
        0.0,
        7e-3,
    ),
    video: NamedTolerance::new("video_depth_anything metric video", 0.0, 1.3e-4).on_backend(
        TestBackend::Cuda,
        0.0,
        1.5e-1,
    ),
    stream: NamedTolerance::new("video_depth_anything metric stream", 0.0, 9e-5).on_backend(
        TestBackend::Cuda,
        0.0,
        8e-2,
    ),
};

/// The `f32` tolerances of a fixture's head: [`METRIC_F32`] for upstream's
/// metric model, else [`F32`].
pub fn f32_tolerances(fixture: &VideoFixture) -> &'static Tolerances {
    if fixture.metric { &METRIC_F32 } else { &F32 }
}

/// How far bunsen's own preprocessing of the window's frames may be from the
/// reference's window input: the mean over every value, and the largest, in
/// normalized units. Both read the same PNG frames and resize them in float
/// (bunsen's `BicubicUnaliased`, OpenCV's `INTER_CUBIC`), so the gap is
/// float rounding alone: `1.1e-7` and `1.7e-6`, the same on every backend.
/// Each about 3x its worst measurement; one bound on every backend.
///
/// Their worst measurements on each backend and dtype are in the tolerance
/// ledger, `validation/tolerances.yml`
/// (`depth::dense_prediction::depth_anything` / `video_depth_anything
/// preprocess mean`, `video_depth_anything preprocess max`).
pub const PREPROCESS: PreprocessBounds = PreprocessBounds {
    mean: NamedBound::new("video_depth_anything preprocess mean", 3e-7),
    max: NamedBound::new("video_depth_anything preprocess max", 5e-6),
};

/// `values` over `peak`.
fn over(
    values: &[f32],
    peak: f32,
) -> Vec<f32> {
    values.iter().map(|v| v / peak).collect()
}

/// The clip's extracted frames, held to a fixture's digests,
/// `frame_sha256`, as they are read.
///
/// # Panics
/// When the frames' directory does not read.
pub fn clip_frames(
    frame_sha256: &[String],
    cache: &bunsen::data::resources::ResourceCache,
) -> CheckedFrames<ImageFileFrames> {
    let dir = FIXTURES.frames_dir(cache, &CLIP);
    let frames = ImageFileFrames::try_from_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e:#}; {}", dir.display(), FIXTURES.how_to_make()));
    CheckedFrames::new(frames, frame_sha256.to_vec(), FIXTURES.how_to_make())
}

/// bunsen's own preprocessing of the clip's first [`WINDOW`] frames (the
/// card's eval transform, through the frame source) against the reference's
/// window input.
///
/// # Panics
/// When a frame does not read or is not the fixture's.
pub fn preprocess_gap(
    fixture: &VideoFixture,
    card: &ImageModelCard,
    frames: CheckedFrames<ImageFileFrames>,
    reference: Tensor<4>,
    device: &Device,
) -> PreprocessGap {
    let ours: Vec<Tensor<3>> = frames
        .eval_inputs(&card.transform, device)
        .take(WINDOW)
        .map(|item| {
            let (input, geometry) = item.expect("a frame's input");
            assert_eq!(geometry.input, fixture.input_hw, "the input's size");
            input
        })
        .collect();
    let gap = (Tensor::stack::<4>(ours, 0) - reference).abs();
    PreprocessGap {
        mean: tensor_to_vec_as::<f32, _>(&gap.clone().mean())[0],
        max: tensor_to_vec_as::<f32, _>(&gap.max())[0],
    }
}

/// The model check: the reference's window input through the model, chunked
/// as the video driver runs it; each frame's map's statistics (its mean,
/// standard deviation, least and greatest value) and block means against the
/// fixture, every value over the window's peak.
///
/// # Returns
/// The worst difference, over the peak.
///
/// # Panics
/// When a value is out of `tol`.
pub fn check_window(
    row: &str,
    model: &dyn ImageDensePredictor,
    card: &ImageModelCard,
    fixture: &VideoFixture,
    input: Tensor<4>,
    tol: &NamedTolerance,
) -> f32 {
    let depth = card.depth();
    let device = input.device();
    let mut dense = model.forward_dense_chunked(input, VideoDepthConfig::new().frame_chunk);
    let [map]: [Tensor<4>; 1] = dense
        .take(&depth.depth_set)
        .expect("the depth set")
        .maps
        .try_into()
        .expect("one depth map");
    let [frames, channels, h, w] = map.dims();
    assert_eq!(
        (frames, channels, [h, w]),
        (WINDOW, 1, fixture.input_hw),
        "{row}: the window's maps"
    );
    let values = tensor_to_vec_as::<f32, _>(&map.cast(DType::F32));
    let mut stats = Vec::with_capacity(WINDOW * 4);
    let mut blocks = Vec::with_capacity(WINDOW * BLOCKS * BLOCKS);
    for frame in values.chunks_exact(h * w) {
        let n = frame.len() as f64;
        let mean = frame.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let var = frame
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / n;
        let low = frame.iter().copied().fold(f32::MAX, f32::min);
        let high = frame.iter().copied().fold(f32::MIN, f32::max);
        stats.extend([mean as f32, var.sqrt() as f32, low, high]);
        blocks.extend(block_means(frame, [h, w]));
    }
    let peak = fixture.window_peak();
    let expected_stats: Vec<f32> = fixture.window_stats.iter().flatten().copied().collect();
    let (account, worst, misses) = worse(
        compare(
            &over(&stats, peak),
            &over(&expected_stats, peak),
            tol,
            &device,
        ),
        &["mean", "standard deviation", "least", "greatest"],
        compare(
            &over(&blocks, peak),
            &over(&fixture.window_blocks, peak),
            tol,
            &device,
        ),
        "block",
    );
    assert_eq!(misses, 0, "{row}: the window out, worst its {account}");
    println!("{row} window: {account} (over the peak {peak})");
    worst
}

/// A fixture's answers on the clip: each frame's depth map's statistics
/// (its mean, least and greatest value) and grid of pixels, at the clip's
/// size, and their peak.
struct ClipAnswers<'a> {
    frame_hw: [usize; 2],
    stats: &'a [[f32; 3]],
    samples: &'a [f32],
    peak: f32,
}

/// A clip's depth maps against a fixture's answers, every value over their
/// peak; `what` names the check.
///
/// # Returns
/// The worst difference, over the peak.
///
/// # Panics
/// When a map is not of the answers' size, or a value is out of `tol`.
fn check_clip_maps(
    row: &str,
    what: &str,
    maps: &[DepthMap],
    expected: ClipAnswers<'_>,
    device: &Device,
    tol: &NamedTolerance,
) -> f32 {
    let ClipAnswers {
        frame_hw,
        stats: expected_stats,
        samples: expected_samples,
        peak,
    } = expected;
    assert_eq!(maps.len(), CLIP.frames, "{row}: a map per frame");
    let [rows, cols] = frame_hw.map(grid);
    let mut stats = Vec::with_capacity(CLIP.frames * 3);
    let mut samples = Vec::with_capacity(CLIP.frames * GRID * GRID);
    for map in maps {
        assert_eq!(map.size(), frame_hw, "{row}: the map's size");
        let [low, high] = map.range().expect("a depth");
        stats.extend([map.mean().expect("a depth") as f32, low, high]);
        samples.extend(
            rows.iter()
                .flat_map(|&y| cols.iter().map(move |&x| (y, x)))
                .map(|(y, x)| map.get(y, x)),
        );
    }
    let expected_stats: Vec<f32> = expected_stats.iter().flatten().copied().collect();
    let (account, worst, misses) = worse(
        compare(
            &over(&stats, peak),
            &over(&expected_stats, peak),
            tol,
            device,
        ),
        &["mean", "least", "greatest"],
        compare(
            &over(&samples, peak),
            &over(expected_samples, peak),
            tol,
            device,
        ),
        "sample",
    );
    assert_eq!(misses, 0, "{row}: the {what} out, worst its {account}");
    println!("{row} {what}: {account} (over the peak {peak})");
    worst
}

/// The video check: the clip's frames, read from their directory through the
/// video driver (the card's eval transform, the model's windows, the
/// stitching), each frame's depth map's statistics (its mean, least and
/// greatest value) and grid of pixels against the fixture, every value over
/// the clip's peak.
///
/// # Returns
/// The worst difference, over the peak.
///
/// # Panics
/// When a frame does not read or is not the fixture's, the driver errs, or a
/// value is out of `tol`.
pub fn check_video(
    row: &str,
    model: &dyn ImageDensePredictor,
    card: &ImageModelCard,
    fixture: &VideoFixture,
    frames: CheckedFrames<ImageFileFrames>,
    device: &Device,
    tol: &NamedTolerance,
) -> f32 {
    assert_eq!(frames.frames_left(), Some(CLIP.frames), "{row}: the frames");
    let maps =
        try_estimate_video_depth_frames(model, card, frames, device, &VideoDepthConfig::new())
            .expect("a video depth run")
            .collect::<Result<Vec<_>, _>>()
            .unwrap_or_else(|e| panic!("{row}: {e:#}"));
    let expected = ClipAnswers {
        frame_hw: fixture.frame_hw,
        stats: &fixture.video_stats,
        samples: &fixture.video_samples,
        peak: fixture.video_peak(),
    };
    check_clip_maps(row, "video", &maps, expected, device, tol)
}

/// The stream check: the clip's frames, read from their directory through
/// the streaming driver a frame at a time (the card's eval transform, the
/// model's frame attentions over the cached earlier frames, upstream's
/// schedule), each frame's depth map's statistics and grid of pixels
/// against upstream's `infer_video_depth_one`, every value over the
/// stream's peak.
///
/// # Returns
/// The worst difference, over the peak.
///
/// # Panics
/// When a frame does not read or is not the fixture's, the driver errs, or a
/// value is out of `tol`.
pub fn check_stream(
    row: &str,
    model: &dyn ImageDensePredictor,
    card: &ImageModelCard,
    fixture: &StreamFixture,
    frames: CheckedFrames<ImageFileFrames>,
    device: &Device,
    tol: &NamedTolerance,
) -> f32 {
    assert_eq!(frames.frames_left(), Some(CLIP.frames), "{row}: the frames");
    let maps =
        try_stream_video_depth_frames(model, card, frames, device, &VideoDepthStreamConfig::new())
            .expect("a video depth stream")
            .collect::<Result<Vec<_>, _>>()
            .unwrap_or_else(|e| panic!("{row}: {e:#}"));
    let expected = ClipAnswers {
        frame_hw: fixture.frame_hw,
        stats: &fixture.stream_stats,
        samples: &fixture.stream_samples,
        peak: fixture.stream_peak(),
    };
    check_clip_maps(row, "stream", &maps, expected, device, tol)
}

/// The card's facts against the reference's, as the fixture records them:
/// relative inverse depth, or metres for upstream's metric model, at the
/// input's stride, resized to the source bilinearly, corner-aligned; the
/// model's window upstream's; the transform `infer_video_depth`'s.
pub fn check_card(
    row: &str,
    model: &dyn ImageDensePredictor,
    card: &ImageModelCard,
    fixture: &VideoFixture,
) {
    let depth = card.depth();
    let kind = if fixture.metric {
        DepthKind::Metric
    } else {
        DepthKind::RelativeInverse
    };
    assert_eq!(depth.kind, kind, "{row}: the depth's kind");
    assert_eq!(
        depth.resize,
        SourceMapResize::bilinear(true),
        "{row}: corner-aligned bilinear resizes"
    );
    assert_eq!(model.dense_frames(), Some(WINDOW), "{row}: the window");
    assert_eq!(
        model
            .dense_set_strides(&depth.depth_set)
            .expect("the depth set's strides"),
        vec![[Ratio::from(1); 2]],
        "{row}: the map at the input's size"
    );
    assert_eq!(
        (card.transform.crop_mode, card.transform.interpolation),
        (
            ImageCropMode::FitMultiple {
                multiple: 14,
                rule: ImageFitRule::LowerBound,
            },
            ImageInterpolation::BicubicUnaliased
        ),
        "{row}: each side at least 518 and a multiple of 14, OpenCV's bicubic"
    );
    assert_eq!(
        input_key(&card.transform),
        fixture.input_key,
        "{row}: the card's transform is the fixture's"
    );
}
