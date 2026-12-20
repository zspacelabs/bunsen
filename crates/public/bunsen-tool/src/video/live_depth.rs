//! [`LiveDepthRun`]: a live source's depth, frame by frame, to a sink.

use std::{
    collections::VecDeque,
    time::{
        Duration,
        Instant,
    },
};

use bunsen::{
    errors::BunsenResult,
    kits::images::support::{
        card::ImageModelCard,
        dense::ImageDensePredictor,
    },
};
use burn::tensor::Device;
use image::RgbImage;
use serde::Serialize;

use crate::video::{
    LiveDepthView,
    LiveFrameCounts,
    LiveFrameReader,
    LiveFrames,
    VideoDepthMode,
};

/// Whether a live run goes on after a picture is shown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiveDepthControl {
    /// Go on.
    Continue,

    /// Stop: the window was closed.
    Stop,
}

/// A live run's progress, as a sink shows it with each picture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct LiveDepthStatus {
    /// The pictures shown, this one counted.
    pub shown: usize,

    /// The pictures a second over the last
    /// [`LiveRateMeter::SPAN`], once there are two.
    pub rate: Option<f64>,

    /// The source's frames so far: read, taken by the model, dropped.
    pub frames: LiveFrameCounts,
}

/// Where a live run's pictures go: a preview window, or a test's record.
pub trait LiveDepthSink {
    /// Shows `picture`, a frame's depth (with the frame, by the view), the
    /// run's `status` so far.
    ///
    /// # Returns
    /// Whether the run goes on: [`Stop`](LiveDepthControl::Stop) when the
    /// viewer closed the window.
    ///
    /// # Errors
    /// The sink's own: a window that cannot draw.
    fn try_show(
        &mut self,
        picture: &RgbImage,
        status: &LiveDepthStatus,
    ) -> BunsenResult<LiveDepthControl>;
}

/// The rate of events over the last [`SPAN`](Self::SPAN): a live run's
/// pictures a second.
#[derive(Clone, Debug, Default)]
pub struct LiveRateMeter {
    times: VecDeque<Instant>,
}

impl LiveRateMeter {
    /// The span the rate is over.
    pub const SPAN: Duration = Duration::from_secs(5);

    /// Counts an event at `now`; forgets those older than the span.
    pub fn tick(
        &mut self,
        now: Instant,
    ) {
        self.times.push_back(now);
        while self
            .times
            .front()
            .is_some_and(|&t| now.duration_since(t) > Self::SPAN)
        {
            self.times.pop_front();
        }
    }

    /// The events a second, from the first to the last in the span: `None`
    /// before two, or over no time.
    pub fn rate(&self) -> Option<f64> {
        let (first, last) = (self.times.front()?, self.times.back()?);
        let seconds = last.duration_since(*first).as_secs_f64();
        (self.times.len() > 1 && seconds > 0.0).then(|| (self.times.len() - 1) as f64 / seconds)
    }
}

/// What a live run did: the pictures shown, the source's frames, the time.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct LiveDepthReport {
    /// The pictures shown: a depth map each.
    pub shown: usize,

    /// The source's frames: read, taken by the model, and dropped while it
    /// was busy (or waiting when it stopped).
    pub frames: LiveFrameCounts,

    /// The seconds from the first picture to the last.
    pub seconds: f64,
}

impl LiveDepthReport {
    /// The pictures a second, over the run.
    pub fn rate(&self) -> Option<f64> {
        (self.shown > 1 && self.seconds > 0.0).then(|| (self.shown - 1) as f64 / self.seconds)
    }
}

/// A live run: a video depth model over a live source's newest frames
/// ([`LiveFrames`], fed by a [`LiveFrameReader`]), each depth map composed by
/// its [`view`](Self::view) and shown on a [`LiveDepthSink`].
///
/// - [`Streaming`](VideoDepthMode::Streaming): a frame at a time; each map is
///   shown as soon as the model has run it, and the frames captured meanwhile
///   are dropped but the newest.
/// - [`Windowed`](VideoDepthMode::Windowed): the driver takes frames as they
///   come until it has a window's new frames (22 after the first window's 32),
///   runs the window, and yields the window's final maps at once; the frames
///   captured while it runs are dropped but the newest. A frame's map is shown
///   after the rest of its window is captured and the window has run, and a
///   window's last 8 (the blend's) after the next one has too.
#[derive(Clone, Copy)]
pub struct LiveDepthRun<'a> {
    /// The video depth model.
    pub model: &'a dyn ImageDensePredictor,

    /// Its card.
    pub card: &'a ImageModelCard,

    /// The device it runs on.
    pub device: &'a Device,

    /// How it runs over the frames.
    pub mode: VideoDepthMode,

    /// A window's frames per chunk of its per-frame parts, windowed.
    pub frame_chunk: usize,

    /// What is shown of each frame.
    pub view: LiveDepthView,
}

impl LiveDepthRun<'_> {
    /// How often the run logs its progress, under `-v`.
    pub const LOG_EVERY: Duration = Duration::from_secs(5);

    /// Runs the model over `reader`'s frames, showing each depth map on
    /// `sink`, until the sink stops the run, the reader's slot closes (a
    /// Ctrl-C), or the source ends; then stops the reader (its source
    /// dropped and its thread joined) and reports.
    ///
    /// A map made after the stop is not shown. A frame's error after the
    /// stop is the stop's (a camera's `ffmpeg` gets the terminal's Ctrl-C
    /// too), and ends the run cleanly.
    ///
    /// # Errors
    /// The driver's ([`VideoDepthMode::try_estimate`]): up front, and a
    /// frame's before the stop (the source's, the model's); the picture's
    /// ([`LiveDepthView::try_compose`]); the sink's. The reader is stopped
    /// on every path.
    pub fn try_run(
        &self,
        reader: LiveFrameReader,
        sink: &mut dyn LiveDepthSink,
    ) -> BunsenResult<LiveDepthReport> {
        let kind = self.card.try_depth()?.kind;
        let slot = reader.slot().clone();
        let mut frames = LiveFrames::new(slot.clone(), reader.frame_rate());
        let kept = self.view.shows_frames().then(|| frames.keep_frames());
        let maps =
            self.mode
                .try_estimate(self.model, self.card, frames, self.device, self.frame_chunk)?;
        let mut meter = LiveRateMeter::default();
        let mut first = None;
        let mut last = Instant::now();
        let mut logged = Instant::now();
        let mut shown = 0;
        for map in maps {
            if slot.is_closed() {
                break;
            }
            let map = match map {
                Ok(map) => map,
                // The stop came while the frame was read.
                Err(e) if slot.is_closed() => {
                    log::debug!("after the stop: {e}");
                    break;
                }
                Err(e) => return Err(e),
            };
            let frame = kept.as_ref().and_then(|kept| kept.pop());
            let picture = self.view.try_compose(frame.as_ref(), &map, kind)?;
            last = Instant::now();
            first.get_or_insert(last);
            meter.tick(last);
            shown += 1;
            let status = LiveDepthStatus {
                shown,
                rate: meter.rate(),
                frames: slot.counts(),
            };
            if last.duration_since(logged) >= Self::LOG_EVERY {
                logged = last;
                log::info!(
                    "{shown} maps shown ({}/s); frames: {} read, {} dropped",
                    status
                        .rate
                        .map_or_else(|| "-".to_string(), |r| format!("{r:.1}")),
                    status.frames.posted,
                    status.frames.dropped,
                );
            }
            if sink.try_show(&picture, &status)? == LiveDepthControl::Stop {
                slot.close();
                break;
            }
        }
        let frames = reader.stop();
        Ok(LiveDepthReport {
            shown,
            frames,
            seconds: first.map_or(0.0, |first| last.duration_since(first).as_secs_f64()),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::Arc,
        thread,
        time::Duration,
    };

    use bunsen::{
        kits::images::{
            depth::driver::testing::{
                toy_video_depth_model,
                toy_video_depth_model_card,
            },
            support::frames::ImageFrameSource,
        },
        support::testing::cpu_device,
    };

    use super::*;
    use crate::video::LiveFrameSlot;

    /// A sink that records the pictures' sizes and statuses, and stops after
    /// `stop_after` pictures when given.
    #[derive(Default)]
    struct RecordingSink {
        sizes: Vec<(u32, u32)>,
        statuses: Vec<LiveDepthStatus>,
        stop_after: Option<usize>,
    }

    impl LiveDepthSink for RecordingSink {
        fn try_show(
            &mut self,
            picture: &RgbImage,
            status: &LiveDepthStatus,
        ) -> BunsenResult<LiveDepthControl> {
            self.sizes.push(picture.dimensions());
            self.statuses.push(*status);
            Ok(if self.stop_after.is_some_and(|n| self.sizes.len() >= n) {
                LiveDepthControl::Stop
            } else {
                LiveDepthControl::Continue
            })
        }
    }

    /// Frames of `[height, width]`, each `pause` apart: `count` of them, or
    /// endless.
    struct CameraFrames {
        size: [u32; 2],
        count: Option<usize>,
        read: usize,
        pause: Duration,
    }

    impl CameraFrames {
        fn new(count: Option<usize>) -> Self {
            Self {
                size: [20, 31],
                count,
                read: 0,
                pause: Duration::from_millis(2),
            }
        }
    }

    impl Iterator for CameraFrames {
        type Item = BunsenResult<RgbImage>;

        fn next(&mut self) -> Option<Self::Item> {
            if self.count.is_some_and(|count| self.read >= count) {
                return None;
            }
            thread::sleep(self.pause);
            self.read += 1;
            let [height, width] = self.size;
            let shade = (self.read * 7 % 256) as u8;
            Some(Ok(RgbImage::from_fn(width, height, |x, y| {
                image::Rgb([shade, (x * 8) as u8, (y * 12) as u8])
            })))
        }
    }

    impl ImageFrameSource for CameraFrames {
        fn frame_rate(&self) -> Option<f64> {
            Some(500.0)
        }
    }

    /// The rate meter: none before two events, then the events a second over
    /// the span, the older ones forgotten.
    #[test]
    fn test_rate_meter() {
        let mut meter = LiveRateMeter::default();
        let start = Instant::now();
        assert_eq!(meter.rate(), None);
        meter.tick(start);
        assert_eq!(meter.rate(), None);
        for i in 1..=10 {
            meter.tick(start + Duration::from_millis(100 * i));
        }
        assert!((meter.rate().unwrap() - 10.0).abs() < 1e-9);
        meter.tick(start + Duration::from_secs(60));
        assert_eq!(meter.rate(), None);
    }

    /// A scripted live source: before each frame the driver asks for, two
    /// frames are posted to the slot, levels `2i` and `2i + 1`, so the
    /// driver gets the newer and the older is dropped; after `requests`
    /// asks, the slot ends.
    struct ScriptedGaps {
        frames: LiveFrames,
        slot: Arc<LiveFrameSlot>,
        requests: usize,
        asked: usize,
    }

    impl Iterator for ScriptedGaps {
        type Item = BunsenResult<RgbImage>;

        fn next(&mut self) -> Option<Self::Item> {
            if self.asked < self.requests {
                for level in [2 * self.asked, 2 * self.asked + 1] {
                    let frame = RgbImage::from_pixel(31, 20, image::Rgb([level as u8, 0, 0]));
                    assert!(self.slot.post(Ok(frame)));
                }
                self.asked += 1;
            } else {
                self.slot.end();
            }
            self.frames.next()
        }
    }

    impl ImageFrameSource for ScriptedGaps {}

    /// The windowed driver over the live frames, with gaps: it sees the
    /// newer of each pair; its first maps come out once it has its first
    /// window (32 frames taken), then in the frames' order, each paired with
    /// the frame it is of; every frame taken has its map, at the end.
    #[test]
    fn test_windowed_driver_over_live_frames() {
        let device = cpu_device();
        let (model, card) = (toy_video_depth_model(), toy_video_depth_model_card());
        let slot = Arc::new(LiveFrameSlot::new());
        let mut frames = LiveFrames::new(slot.clone(), None);
        let kept = frames.keep_frames();
        let source = ScriptedGaps {
            frames,
            slot: slot.clone(),
            requests: 40,
            asked: 0,
        };
        let maps = VideoDepthMode::Windowed
            .try_estimate(&model, &card, source, &device, 4)
            .unwrap();
        let mut levels = vec![];
        for (index, map) in maps.enumerate() {
            let map = map.unwrap();
            if index == 0 {
                assert_eq!(slot.counts().taken, 32);
            }
            assert_eq!(map.size(), [20, 31]);
            levels.push(kept.pop().unwrap().get_pixel(0, 0).0[0]);
        }
        let odd: Vec<u8> = (0..40).map(|i| 2 * i + 1).collect();
        assert_eq!(levels, odd);
        assert!(kept.is_empty());
        assert_eq!(
            slot.counts(),
            LiveFrameCounts {
                posted: 80,
                taken: 40,
                dropped: 40,
            }
        );
    }

    /// The live loop, headless, through the toy Video Depth Anything model
    /// on the CPU: a finite source behind the reader, each mode and view;
    /// every frame the model took is a picture of the view's size, and
    /// every frame read was taken or dropped; the reader is stopped.
    #[test]
    fn test_live_loop_to_the_source_end() {
        let device = cpu_device();
        let (model, card) = (toy_video_depth_model(), toy_video_depth_model_card());
        for mode in [VideoDepthMode::Streaming, VideoDepthMode::Windowed] {
            for view in [LiveDepthView::Dual, LiveDepthView::Depth] {
                let run = LiveDepthRun {
                    model: &model,
                    card: &card,
                    device: &device,
                    mode,
                    frame_chunk: 4,
                    view,
                };
                let reader = LiveFrameReader::try_spawn(CameraFrames::new(Some(40))).unwrap();
                let mut sink = RecordingSink::default();
                let report = run.try_run(reader, &mut sink).unwrap();
                let what = format!("{mode:?} {view:?}: {report:?}");
                assert!(report.shown >= 1, "{what}");
                assert_eq!(report.shown, sink.sizes.len(), "{what}");
                assert_eq!(report.frames.posted, 40, "{what}");
                assert_eq!(report.frames.taken, report.shown, "{what}");
                assert_eq!(report.frames.taken + report.frames.dropped, 40, "{what}");
                let [height, width] = view.size([20, 31]);
                assert!(
                    sink.sizes
                        .iter()
                        .all(|&size| size == (width as u32, height as u32)),
                    "{what}: {:?}",
                    sink.sizes
                );
                let shown: Vec<usize> = sink.statuses.iter().map(|s| s.shown).collect();
                assert_eq!(shown, (1..=report.shown).collect::<Vec<_>>(), "{what}");
            }
        }
    }

    /// The sink's stop ends a run over an endless source: the pictures stop
    /// at the sink's count, the reader is joined, and the counts add up.
    #[test]
    fn test_live_loop_stopped_by_the_sink() {
        let device = cpu_device();
        let (model, card) = (toy_video_depth_model(), toy_video_depth_model_card());
        let run = LiveDepthRun {
            model: &model,
            card: &card,
            device: &device,
            mode: VideoDepthMode::Streaming,
            frame_chunk: 4,
            view: LiveDepthView::Dual,
        };
        let reader = LiveFrameReader::try_spawn(CameraFrames::new(None)).unwrap();
        let slot = reader.slot().clone();
        let mut sink = RecordingSink {
            stop_after: Some(3),
            ..Default::default()
        };
        let report = run.try_run(reader, &mut sink).unwrap();
        assert_eq!(report.shown, 3);
        assert!(slot.is_closed());
        assert_eq!(report.frames.taken, 3);
        assert_eq!(report.frames.waiting(), 0);
        assert_eq!(
            report.frames.taken + report.frames.dropped,
            report.frames.posted
        );
        // The reader's thread is gone: only the test holds the slot.
        assert_eq!(Arc::strong_count(&slot), 1);
    }

    /// The slot's close (a Ctrl-C) ends a windowed run mid-window: the run
    /// ends cleanly, the reader stopped.
    #[test]
    fn test_live_loop_stopped_by_a_close() {
        let device = cpu_device();
        let (model, card) = (toy_video_depth_model(), toy_video_depth_model_card());
        let run = LiveDepthRun {
            model: &model,
            card: &card,
            device: &device,
            mode: VideoDepthMode::Windowed,
            frame_chunk: 4,
            view: LiveDepthView::Depth,
        };
        let reader = LiveFrameReader::try_spawn(CameraFrames::new(None)).unwrap();
        let slot = reader.slot().clone();
        let closer = {
            let slot = slot.clone();
            thread::spawn(move || {
                thread::sleep(Duration::from_millis(100));
                slot.close();
            })
        };
        let mut sink = RecordingSink::default();
        let report = run.try_run(reader, &mut sink).unwrap();
        closer.join().unwrap();
        assert_eq!(report.shown, sink.sizes.len());
        assert_eq!(report.frames.waiting(), 0);
        assert_eq!(
            report.frames.taken + report.frames.dropped,
            report.frames.posted
        );
        assert_eq!(Arc::strong_count(&slot), 1);
    }

    /// The committed clip through `ffmpeg` behind the reader, streaming:
    /// each picture the clip's frame and its depth, side by side. Skipped,
    /// saying so, without an `ffmpeg` on the PATH.
    #[cfg(feature = "ffmpeg")]
    #[test]
    fn test_live_loop_over_the_clip_through_ffmpeg() {
        use bunsen::kits::images::support::frames::FfmpegFrames;

        if let Err(e) = FfmpegFrames::try_ffmpeg_version() {
            eprintln!("test_live_loop_over_the_clip_through_ffmpeg: skipped: {e}");
            return;
        }
        let clip = bunsen_test_images::CALLE_MORELOS;
        let device = cpu_device();
        let (model, card) = (toy_video_depth_model(), toy_video_depth_model_card());
        let run = LiveDepthRun {
            model: &model,
            card: &card,
            device: &device,
            mode: VideoDepthMode::Streaming,
            frame_chunk: 4,
            view: LiveDepthView::Dual,
        };
        let source = FfmpegFrames::try_open_file(clip.path()).unwrap();
        let reader = LiveFrameReader::try_spawn(source).unwrap();
        assert!(reader.frame_rate().is_some());
        let mut sink = RecordingSink::default();
        let report = run.try_run(reader, &mut sink).unwrap();
        assert_eq!(report.frames.posted, clip.frames);
        assert_eq!(report.frames.taken, report.shown);
        assert_eq!(report.frames.taken + report.frames.dropped, clip.frames);
        assert!(sink.sizes.iter().all(|&size| size == (1280, 360)));
    }
}
