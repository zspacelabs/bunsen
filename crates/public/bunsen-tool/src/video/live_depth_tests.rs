//! `video depth live`'s run end to end, headless: a test camera behind the
//! reader, the toy Video Depth Anything model on the CPU, a record in place
//! of the window, on a manual clock.
//!
//! The model's runs take no time on the manual clock but what a test gives
//! them ([`TimedModel`]): the warm-up's two runs D0 each, and an overrun
//! where a test injects one. The sampler's waits move the clock to each
//! sample's time, and nothing else moves it, so each frame is sampled at
//! its time exactly; the record takes each picture at once, at its time.

use std::{
    sync::{
        Arc,
        atomic::{
            AtomicUsize,
            Ordering,
        },
    },
    thread,
    time::{
        Duration,
        Instant,
    },
};

use bunsen::{
    blocks::images::models::dense_prediction::{
        DenseFrameCache,
        DensePredictionModel,
    },
    errors::{
        BunsenError,
        BunsenResult,
        testing::ErrorMatcher,
    },
    kits::images::{
        depth::driver::testing::{
            toy_video_depth_model,
            toy_video_depth_model_card,
        },
        support::{
            card::ImageModelCard,
            dense::{
                DenseMaps,
                ImageDensePredictor,
            },
            encoder::{
                ImageEncoder,
                ImageFeatures,
            },
            frames::ImageFrameSource,
        },
    },
    public::num_rational::Ratio,
    support::testing::cpu_device,
};
use burn::{
    Tensor,
    tensor::Device,
};
use image::RgbImage;

use super::*;
use crate::video::testing::LiveManualClock;

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

/// The warm-up's run time on the manual clock: D0.
const D0: Duration = Duration::from_millis(320);

/// The toy model, each of its runs (a window, or a streamed frame) moving
/// `clock` on by its cost: `costs[i]` for the `i`-th run, none past them.
#[derive(Debug)]
struct TimedModel {
    model: DensePredictionModel,
    clock: LiveManualClock,
    costs: Vec<Duration>,
    runs: AtomicUsize,
}

impl TimedModel {
    /// The toy model, the warm-up's two runs D0 each, then `costs` (the live
    /// runs').
    fn new(
        clock: &LiveManualClock,
        costs: &[Duration],
    ) -> Self {
        Self {
            model: toy_video_depth_model(),
            clock: clock.clone(),
            costs: [D0, D0].iter().chain(costs).copied().collect(),
            runs: AtomicUsize::new(0),
        }
    }

    /// A run: the clock moved on by its cost.
    fn run(&self) {
        let run = self.runs.fetch_add(1, Ordering::SeqCst);
        if let Some(&cost) = self.costs.get(run) {
            self.clock.advance(cost);
        }
    }
}

impl ImageEncoder for TimedModel {
    fn input_channels(&self) -> usize {
        self.model.input_channels()
    }

    fn forward_features(
        &self,
        images: Tensor<4>,
    ) -> ImageFeatures {
        self.model.forward_features(images)
    }

    fn forward_intermediates(
        &self,
        images: Tensor<4>,
    ) -> Vec<Tensor<4>> {
        self.model.forward_intermediates(images)
    }
}

impl ImageDensePredictor for TimedModel {
    fn dense_set_names(&self) -> Vec<String> {
        self.model.dense_set_names()
    }

    fn dense_set_strides(
        &self,
        name: &str,
    ) -> Option<Vec<[Ratio<usize>; 2]>> {
        self.model.dense_set_strides(name)
    }

    fn dense_input_multiple(&self) -> [usize; 2] {
        self.model.dense_input_multiple()
    }

    fn forward_dense(
        &self,
        images: Tensor<4>,
    ) -> DenseMaps {
        self.model.forward_dense(images)
    }

    fn dense_frames(&self) -> Option<usize> {
        self.model.dense_frames()
    }

    fn forward_dense_chunked(
        &self,
        images: Tensor<4>,
        chunk: usize,
    ) -> DenseMaps {
        self.run();
        self.model.forward_dense_chunked(images, chunk)
    }

    fn forward_dense_streaming(
        &self,
        images: Tensor<4>,
        history: &[&DenseFrameCache],
    ) -> (DenseMaps, DenseFrameCache) {
        self.run();
        self.model.forward_dense_streaming(images, history)
    }
}

/// A test camera: frames of `[20, 31]`, each `pause` apart (real time),
/// their red level the frame's index; `count` of them, or endless; an error
/// in place of frame `fail_at`, the last.
struct CameraFrames {
    count: Option<usize>,
    fail_at: Option<usize>,
    pause: Duration,
    read: usize,
}

impl CameraFrames {
    fn new(count: Option<usize>) -> Self {
        Self {
            count,
            fail_at: None,
            pause: Duration::from_micros(200),
            read: 0,
        }
    }
}

impl Iterator for CameraFrames {
    type Item = BunsenResult<RgbImage>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.count.is_some_and(|count| self.read >= count)
            || self.fail_at.is_some_and(|at| self.read > at)
        {
            return None;
        }
        thread::sleep(self.pause);
        self.read += 1;
        if self.fail_at == Some(self.read - 1) {
            return Some(Err(BunsenError::sys("the camera is gone")));
        }
        let level = self.read as u8;
        Some(Ok(RgbImage::from_fn(31, 20, |x, y| {
            image::Rgb([level, (x * 8) as u8, (y * 12) as u8])
        })))
    }
}

impl ImageFrameSource for CameraFrames {}

/// A picture the record took: its size, its time, the run's status.
#[derive(Clone, Copy, Debug)]
struct Shown {
    size: (u32, u32),
    at: Instant,
    status: LiveDepthStatus,
}

/// A sink that records each picture at once, and stops after `stop_after`
/// pictures when given.
#[derive(Default)]
struct RecordingSink {
    shown: Vec<Shown>,
    stop_after: Option<usize>,
}

impl LiveDepthSink for RecordingSink {
    fn try_show(
        &mut self,
        picture: &RgbImage,
        at: Instant,
        status: &LiveDepthStatus,
    ) -> BunsenResult<LiveDepthControl> {
        self.shown.push(Shown {
            size: picture.dimensions(),
            at,
            status: *status,
        });
        Ok(if self.stop_after.is_some_and(|n| self.shown.len() >= n) {
            LiveDepthControl::Stop
        } else {
            LiveDepthControl::Continue
        })
    }

    fn try_poll(&mut self) -> BunsenResult<LiveDepthControl> {
        Ok(LiveDepthControl::Continue)
    }
}

/// A live run's test: the model, its card, the device, the clock, and
/// where the run starts.
struct LiveTest {
    model: TimedModel,
    card: ImageModelCard,
    device: Device,
    clock: LiveManualClock,
    start: Instant,
}

impl LiveTest {
    /// A test whose live runs cost `costs` on the clock.
    fn new(costs: &[Duration]) -> Self {
        let clock = LiveManualClock::default();
        Self {
            model: TimedModel::new(&clock, costs),
            card: toy_video_depth_model_card(),
            device: cpu_device(),
            start: clock.now(),
            clock,
        }
    }

    /// Runs `mode` and `view` over `camera` to `sink`; with the slot, and
    /// whether every thread but the test's is gone: the slot and the clock
    /// held by the test alone.
    fn run(
        &self,
        mode: VideoDepthMode,
        view: LiveDepthView,
        camera: CameraFrames,
        sink: &mut RecordingSink,
        on_start: impl FnOnce(&Arc<LiveFrameSlot>),
    ) -> (BunsenResult<LiveDepthReport>, Arc<LiveFrameSlot>, bool) {
        let run = LiveDepthRun {
            model: &self.model,
            card: &self.card,
            device: &self.device,
            mode,
            frame_chunk: 4,
            view,
            max_rate: None,
            clock: Arc::new(self.clock.clone()),
        };
        let reader = LiveFrameReader::try_spawn(camera).unwrap();
        let slot = reader.slot().clone();
        on_start(&slot);
        let report = run.try_run(reader, sink);
        let alone = Arc::strong_count(&slot) == 1 && Arc::strong_count(&run.clock) == 1;
        (report, slot, alone)
    }
}

/// A shown map, as the record took it: its frame's block and place in it
/// (by the frames' order), its capture time and its time, and the late maps
/// so far.
#[derive(Clone, Copy, Debug)]
struct ShownMap {
    block: usize,
    place: usize,
    captured: Instant,
    at: Instant,
    late: usize,
}

/// The shown maps, in order, for `mode`'s blocks over the toy model's
/// window of 32.
fn shown_maps(
    mode: VideoDepthMode,
    shown: &[Shown],
) -> Vec<ShownMap> {
    let shape = mode.try_live_block_shape(32).unwrap();
    shown
        .iter()
        .enumerate()
        .map(|(index, s)| {
            let (block, place) = if index < shape.first_frames {
                (0, index)
            } else {
                let later = index - shape.first_frames;
                (1 + later / shape.frames, later % shape.frames)
            };
            ShownMap {
                block,
                place,
                captured: s.at - s.status.latency,
                at: s.at,
                late: s.status.late,
            }
        })
        .collect()
}

/// Each block's sampling interval, from block 0 to the last whole one: the
/// capture gap to its first frame from the one before (none for block 0,
/// `None`), and within it. Asserts the frames are sampled on a grid: every
/// gap of a block the same, the gap into it too.
fn block_intervals(maps: &[ShownMap]) -> Vec<Option<Duration>> {
    let blocks = maps.last().map_or(0, |m| m.block);
    (0..blocks)
        .map(|block| {
            let gaps: Vec<Duration> = maps
                .windows(2)
                .filter(|pair| pair[1].block == block)
                .map(|pair| pair[1].captured - pair[0].captured)
                .collect();
            assert!(
                gaps.windows(2).all(|w| w[0] == w[1]),
                "block {block}: {gaps:?}"
            );
            gaps.first().copied()
        })
        .collect()
}

/// From block `from` on: each map is shown its capture gap after the one
/// before within a block, and at a block's first, between half that gap and
/// all of it (the delay falls by at most half a gap a block, never rising):
/// evenly, no burst. None late.
fn assert_even_from(
    maps: &[ShownMap],
    from: usize,
    what: &str,
) {
    for pair in maps.windows(2).filter(|pair| pair[1].block >= from) {
        let (before, map) = (pair[0], pair[1]);
        let captured = map.captured - before.captured;
        let shown = map.at - before.at;
        assert_eq!(map.late, before.late, "{what}: {map:?} late");
        if map.place == 0 {
            assert!(
                shown >= captured / 2 && shown <= captured,
                "{what}: {map:?}: {shown:?} vs {captured:?}"
            );
        } else {
            assert_eq!(shown, captured, "{what}: {map:?}");
        }
    }
}

/// The flow's counts add up: every frame sampled was taken, resampled or
/// left; the camera's frames taken are the sampler's and the warm-up's.
fn assert_flow(
    report: &LiveDepthReport,
    what: &str,
) {
    let flow = report.flow;
    assert_eq!(
        flow.sampled,
        flow.taken + flow.resampled + flow.left,
        "{what}: {report:?}"
    );
    assert_eq!(report.frames.taken, flow.sampled + 1, "{what}: {report:?}");
    assert_eq!(report.frames.waiting(), 0, "{what}: {report:?}");
}

/// To the camera's end, each mode and view: the warm-up is D0 twice; the
/// first block is sampled from the warm-up's end, D0/W apart, and its first
/// map shown at its target delay (2D0 + 8·D0/32 windowed, 2D0 streaming);
/// every frame sampled is taken and shown, none late, each picture of the
/// view's size; the counts add up, and the threads are gone.
#[test]
fn test_live_run_to_the_camera_end() {
    for mode in [VideoDepthMode::Windowed, VideoDepthMode::Streaming] {
        for view in [LiveDepthView::Depth, LiveDepthView::Dual] {
            let what = format!("{mode:?} {view:?}");
            let test = LiveTest::new(&[]);
            let mut camera = CameraFrames::new(Some(150));
            camera.pause = ms(2);
            let mut sink = RecordingSink::default();
            let (report, _, alone) = test.run(mode, view, camera, &mut sink, |_| {});
            let report = report.unwrap();
            assert!(alone, "{what}");
            assert_eq!(
                report.warm_up,
                Some(LiveWarmUp {
                    cold: D0,
                    window_time: D0,
                }),
                "{what}"
            );
            assert!(report.shown >= 1, "{what}: {report:?}");
            assert_eq!(report.shown, sink.shown.len(), "{what}");
            assert_eq!(report.flow.taken, report.shown, "{what}: {report:?}");
            assert_eq!(report.flow.left, 0, "{what}: {report:?}");
            assert_eq!(report.late, 0, "{what}: {report:?}");
            assert_flow(&report, &what);
            assert_eq!(report.frames.posted, 150, "{what}: {report:?}");
            let [height, width] = view.size([20, 31]);
            assert!(
                sink.shown
                    .iter()
                    .all(|s| s.size == (width as u32, height as u32)),
                "{what}"
            );
            let counts: Vec<usize> = sink.shown.iter().map(|s| s.status.shown).collect();
            assert_eq!(counts, (1..=report.shown).collect::<Vec<_>>(), "{what}");
            // The sampling starts at the warm-up's end, 2·D0 in.
            let first_delay = match mode {
                VideoDepthMode::Windowed => D0 * 2 + D0 / 4,
                VideoDepthMode::Streaming => D0 * 2,
            };
            let maps = shown_maps(mode, &sink.shown);
            assert_eq!(maps[0].captured, test.start + D0 * 2, "{what}");
            assert_eq!(maps[0].at, test.start + D0 * 2 + first_delay, "{what}");
            let intervals = block_intervals(&maps);
            if mode == VideoDepthMode::Windowed && !intervals.is_empty() {
                assert_eq!(intervals[0], Some(D0 / 32), "{what}");
            }
        }
    }
}

/// A steady run, stopped by the sink: the frames sampled on a grid, each
/// block's interval no longer than the last's (the model takes no time, so
/// D only falls; windowed, from the second block, the first's W 32); the maps
/// shown as evenly as their frames were sampled, from the second block on
/// (windowed: the third, the delay rising once to the 22-frame blocks' target);
/// none late; the threads gone.
#[test]
fn test_live_run_steady_spacing() {
    for (mode, stop_after) in [
        (VideoDepthMode::Windowed, 32 + 22 * 5),
        (VideoDepthMode::Streaming, 30),
    ] {
        let what = format!("{mode:?}");
        let test = LiveTest::new(&[]);
        let mut sink = RecordingSink {
            stop_after: Some(stop_after),
            ..Default::default()
        };
        let (report, slot, alone) = test.run(
            mode,
            LiveDepthView::Depth,
            CameraFrames::new(None),
            &mut sink,
            |_| {},
        );
        let report = report.unwrap();
        assert!(alone && slot.is_closed(), "{what}");
        assert_eq!(report.shown, stop_after, "{what}");
        assert_eq!(report.late, 0, "{what}: {report:?}");
        assert_flow(&report, &what);
        let maps = shown_maps(mode, &sink.shown);
        // D/W: the windowed first block's W is 32, the others' 22.
        let intervals: Vec<Duration> = block_intervals(&maps)
            .into_iter()
            .skip(usize::from(mode == VideoDepthMode::Windowed))
            .flatten()
            .collect();
        assert!(
            intervals.windows(2).all(|w| w[1] <= w[0]),
            "{what}: {intervals:?}"
        );
        assert!(report.window_time.unwrap() <= D0, "{what}: {report:?}");
        let from = match mode {
            VideoDepthMode::Windowed => 2,
            VideoDepthMode::Streaming => 1,
        };
        assert_even_from(&maps, from, &what);
    }
}

/// An overrun: the processor's run over block 3 takes 3·D0. The maps it
/// yields come late and are shown at once (windowed: block 2's last 8 too),
/// and the next block's may; D rises by half,
/// so block 5, the first paced after it, samples sparser than block 2; from
/// there the maps are shown evenly again, none late, each block no sparser
/// than the last.
#[test]
fn test_live_run_overrun_recovers() {
    for (mode, stop_after) in [
        (VideoDepthMode::Windowed, 32 + 22 * 10),
        (VideoDepthMode::Streaming, 40),
    ] {
        let what = format!("{mode:?}");
        // The live runs: blocks 0 to 2 free, block 3 overruns.
        let overrun = 3;
        let mut costs = vec![Duration::ZERO; overrun];
        costs.push(D0 * 3);
        let test = LiveTest::new(&costs);
        let mut sink = RecordingSink {
            stop_after: Some(stop_after),
            ..Default::default()
        };
        let (report, _, alone) = test.run(
            mode,
            LiveDepthView::Depth,
            CameraFrames::new(None),
            &mut sink,
            |_| {},
        );
        let report = report.unwrap();
        assert!(alone, "{what}");
        assert!(report.late > 0, "{what}: {report:?}");
        assert_flow(&report, &what);
        let maps = shown_maps(mode, &sink.shown);
        let late_blocks: Vec<usize> = maps
            .windows(2)
            .filter(|pair| pair[1].late > pair[0].late)
            .map(|pair| pair[1].block)
            .collect();
        assert!(
            late_blocks
                .iter()
                .all(|block| (overrun - 1..=overrun + 1).contains(block)),
            "{what}: {late_blocks:?}"
        );
        let paced = overrun + 2;
        let intervals =
            block_intervals(&maps[maps.iter().position(|m| m.block == paced).unwrap()..]);
        let before = maps
            .windows(2)
            .find(|pair| pair[1].block == overrun - 1 && pair[1].place == 1)
            .map(|pair| pair[1].captured - pair[0].captured)
            .unwrap_or_else(|| {
                // Streaming: the gap into block 2.
                maps[overrun - 1].captured - maps[overrun - 2].captured
            });
        let after: Vec<Duration> = intervals.into_iter().flatten().collect();
        assert!(after[0] > before, "{what}: {before:?} then {after:?}");
        assert!(after.windows(2).all(|w| w[1] <= w[0]), "{what}: {after:?}");
        assert_even_from(&maps, paced + 1, &what);
    }
}

/// A close of the reader's slot (a Ctrl-C) mid-run, each mode: the run
/// ends cleanly, the counts add up, the threads are gone.
#[test]
fn test_live_run_stopped_by_a_close() {
    for mode in [VideoDepthMode::Windowed, VideoDepthMode::Streaming] {
        let what = format!("{mode:?}");
        let test = LiveTest::new(&[]);
        let mut sink = RecordingSink::default();
        let mut closer = None;
        let (report, slot, alone) = test.run(
            mode,
            LiveDepthView::Dual,
            CameraFrames::new(None),
            &mut sink,
            |slot| {
                let slot = slot.clone();
                closer = Some(thread::spawn(move || {
                    thread::sleep(ms(400));
                    slot.close();
                }));
            },
        );
        closer.unwrap().join().unwrap();
        let report = report.unwrap();
        assert!(slot.is_closed(), "{what}");
        assert!(alone, "{what}");
        assert_eq!(report.shown, sink.shown.len(), "{what}");
        assert_flow(&report, &what);
    }
}

/// The camera's error before any stop ends the run with it, the threads
/// joined.
#[test]
fn test_live_run_camera_error() {
    for (mode, fail_at) in [
        (VideoDepthMode::Windowed, 0),
        (VideoDepthMode::Windowed, 60),
        (VideoDepthMode::Streaming, 5),
    ] {
        let test = LiveTest::new(&[]);
        let mut camera = CameraFrames::new(None);
        camera.fail_at = Some(fail_at);
        camera.pause = ms(1);
        let mut sink = RecordingSink::default();
        let (report, _, alone) = test.run(mode, LiveDepthView::Depth, camera, &mut sink, |_| {});
        ErrorMatcher::sys()
            .message_contains("the camera is gone")
            .assert_err(&report);
        assert!(alone, "{mode:?} {fail_at}");
    }
}

/// The committed clip through `ffmpeg` behind the reader, streaming, to
/// its end: each picture the clip's frame and its depth, side by side;
/// every frame sampled shown. Skipped, saying so, without an `ffmpeg` on the
/// PATH.
#[cfg(feature = "ffmpeg")]
#[test]
fn test_live_run_over_the_clip_through_ffmpeg() {
    use bunsen::kits::images::support::frames::FfmpegFrames;

    if let Err(e) = FfmpegFrames::try_ffmpeg_version() {
        eprintln!("test_live_run_over_the_clip_through_ffmpeg: skipped: {e}");
        return;
    }
    let clip = bunsen_test_images::CALLE_MORELOS;
    let test = LiveTest::new(&[]);
    let run = LiveDepthRun {
        model: &test.model,
        card: &test.card,
        device: &test.device,
        mode: VideoDepthMode::Streaming,
        frame_chunk: 4,
        view: LiveDepthView::Dual,
        max_rate: None,
        clock: Arc::new(test.clock.clone()),
    };
    let source = FfmpegFrames::try_open_file(clip.path()).unwrap();
    let reader = LiveFrameReader::try_spawn(source).unwrap();
    let mut sink = RecordingSink::default();
    let report = run.try_run(reader, &mut sink).unwrap();
    assert_eq!(report.frames.posted, clip.frames);
    assert_eq!(report.flow.taken, report.shown);
    assert_eq!(report.flow.left, 0);
    assert_flow(&report, "the clip");
    assert!(sink.shown.iter().all(|s| s.size == (1280, 360)));
}
