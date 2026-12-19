//! The windows and the stitching against upstream Video Depth Anything's own.
//!
//! `testdata/depth_anything/video_depth_anything_stitch.safetensors` is
//! upstream's `infer_video_depth` run on a stand-in model
//! (`validation/tools/gen_vda_stitch_fixtures.py`): each frame an input of
//! its own index, each window's depth seeded maps at the source's size
//! (`3x4`). Per case, the maps of each window (`windows`), the frame each
//! window's inputs held (`window_frames`), and the stitched depth: in
//! float64 (`depth`, upstream's code with its least squares summed in
//! float64) and in float32 (`depth_f32`, upstream's own precision).
//!
//! The driver's windows run on inputs of the same frame indices, through a
//! stand-in run that checks each window's frames and returns the fixture's
//! maps: in `f64` against `depth` to 1e-12, in `f32` against `depth_f32`.

use alloc::{
    boxed::Box,
    format,
    string::ToString,
    vec::Vec,
};

use burn::tensor::{
    DType,
    Tensor,
};
use num_traits::{
    AsPrimitive,
    Float,
};

use super::{
    VideoDepthConfig,
    VideoDepthStitcher,
    windows::{
        VideoDepthRun,
        VideoDepthWindow,
        VideoDepthWindows,
    },
};
use crate::{
    kits::images::support::{
        card::DepthKind,
        source_map::SourceMap,
        transform::ImageGeometry,
    },
    support::testing::{
        ToyFixture,
        cpu_device,
        testdata,
    },
};

/// The fixture's cases: each a clip and its model's depth kind.
const CASES: [(&str, DepthKind); 6] = [
    ("clip50", DepthKind::RelativeInverse),
    ("clip50_metric", DepthKind::Metric),
    ("clip44", DepthKind::RelativeInverse),
    ("clip25", DepthKind::RelativeInverse),
    ("clip20", DepthKind::RelativeInverse),
    ("clip20_metric", DepthKind::Metric),
];

/// Video Depth Anything's window.
const FRAMES: usize = 32;

/// The fixture.
fn fixture() -> ToyFixture {
    ToyFixture::load(
        testdata!("depth_anything/video_depth_anything_stitch.safetensors"),
        &cpu_device(),
    )
}

/// The io tensor `key` on the host, in float64, and its shape.
fn host<const D: usize>(
    fixture: &ToyFixture,
    key: &str,
) -> (Vec<f64>, [usize; D]) {
    let tensor = fixture.io_as::<D>(key, DType::F64);
    let dims = tensor.dims();
    (tensor.into_data().try_to_vec::<f64>().unwrap(), dims)
}

/// One case's run: its windows' maps (as `T`) through the driver's windows
/// and stitching; each yielded map with the frames read when it was.
fn run_case<T>(
    fixture: &ToyFixture,
    case: &str,
    kind: DepthKind,
) -> Vec<(SourceMap<T>, usize)>
where
    T: Float + AsPrimitive<f64>,
    f64: AsPrimitive<T>,
{
    let device = cpu_device();
    let (windows, [count, frames, h, w]) = host::<4>(fixture, &format!("{case}.windows"));
    assert_eq!(frames, FRAMES);
    let (window_frames, _) = host::<2>(fixture, &format!("{case}.window_frames"));
    let (_, [clip, _, _]) = host::<3>(fixture, &format!("{case}.depth"));
    let geometry = ImageGeometry {
        source: [h, w],
        resized: [1, 1],
        offset: [0, 0],
        input: [1, 1],
    };
    let inputs =
        (0..clip).map(move |k| Ok((Tensor::<3>::full([1, 1, 1], k as f32, &device), geometry)));

    let config = VideoDepthConfig::new();
    let mut next = 0;
    let case_name = case.to_string();
    let run = move |window: VideoDepthWindow| {
        assert!(
            next < count,
            "{case_name}: a window more than upstream's {count}"
        );
        assert_eq!(window.geometry, geometry);
        let read: Vec<f64> = window
            .images
            .into_data()
            .convert::<f64>()
            .try_to_vec::<f64>()
            .unwrap();
        assert_eq!(
            read,
            window_frames[next * FRAMES..(next + 1) * FRAMES],
            "{case_name}: window {next}'s frames"
        );
        let size = h * w;
        let maps = (0..FRAMES)
            .map(|f| {
                let at = (next * FRAMES + f) * size;
                SourceMap::new(
                    [h, w],
                    windows[at..at + size].iter().map(|&v| v.as_()).collect(),
                )
            })
            .collect();
        next += 1;
        Ok(maps)
    };
    let mut run = VideoDepthRun::new(
        VideoDepthWindows::new(inputs, FRAMES, &config),
        Box::new(run),
        VideoDepthStitcher::<T>::new(&config, FRAMES, kind),
    );
    let mut out = Vec::new();
    while let Some(map) = run.next() {
        out.push((map.unwrap(), run.frames_read()));
    }
    out
}

/// The largest difference of `maps` from the io tensor `key`, `[frames, h,
/// w]`: every frame there, in order.
fn worst<T: AsPrimitive<f64>>(
    fixture: &ToyFixture,
    key: &str,
    maps: &[(SourceMap<T>, usize)],
) -> f64 {
    let (want, [clip, h, w]) = host::<3>(fixture, key);
    assert_eq!(maps.len(), clip, "{key}: one map per frame");
    maps.iter()
        .flat_map(|(m, _)| {
            assert_eq!(m.size(), [h, w]);
            m.values().iter().map(|&v| v.as_())
        })
        .zip(want)
        .map(|(a, b): (f64, f64)| (a - b).abs())
        .fold(0.0, f64::max)
}

/// Every case, in `f64`: upstream's windows, frame for frame, and its depth
/// to 1e-12; each frame yielded once, in order, when the window that makes
/// it final has read its frames (`32 + 22 w` of them, or the clip).
#[test]
fn test_stitching_matches_upstream_in_f64() {
    let fixture = fixture();
    for (case, kind) in CASES {
        let out = run_case::<f64>(&fixture, case, kind);
        let error = worst(&fixture, &format!("{case}.depth"), &out);
        eprintln!("{case}: f64 worst {error:.3e}");
        assert!(error <= 1e-12, "{case}: f64 worst {error:e}");

        let clip = out.len();
        for (frame, (_, read)) in out.iter().enumerate() {
            let window = if frame < 24 { 0 } else { (frame - 2) / 22 };
            assert_eq!(
                *read,
                (32 + 22 * window).min(clip),
                "{case}: frame {frame} yielded after reading"
            );
        }
    }
}

/// Every case, in `f32`, against upstream's float32 run: the same but for
/// the least squares' sums (float32 there, `f64` here) and rounding.
#[test]
fn test_stitching_matches_upstream_in_f32() {
    let fixture = fixture();
    for (case, kind) in CASES {
        let out = run_case::<f32>(&fixture, case, kind);
        let error = worst(&fixture, &format!("{case}.depth_f32"), &out);
        eprintln!("{case}: f32 worst {error:.3e}");
        assert!(error <= 1e-5, "{case}: f32 worst {error:e}");
    }
}
