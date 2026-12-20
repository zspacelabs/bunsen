//! [`LiveDepthRun`]: a live source's depth, paced, to a sink.

use std::{
    sync::{
        Arc,
        Mutex,
        MutexGuard,
        PoisonError,
        mpsc::{
            Receiver,
            RecvTimeoutError,
            Sender,
            channel,
        },
    },
    thread,
    time::{
        Duration,
        Instant,
    },
};

use bunsen::{
    errors::{
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
    },
    kits::images::support::{
        card::{
            DepthKind,
            ImageModelCard,
        },
        dense::ImageDensePredictor,
        frames::ImageFrameSource,
    },
};
use burn::tensor::Device;
use image::RgbImage;
use serde::Serialize;

use crate::video::{
    LiveBlockFrames,
    LiveBlockShape,
    LiveClock,
    LiveDepthReport,
    LiveDepthView,
    LiveFlowCounts,
    LiveFrameReader,
    LiveFrameSlot,
    LiveFrameStamp,
    LiveHandedFrames,
    LivePacedSampler,
    LivePresentationClock,
    LiveRateMeter,
    LiveSamplerCounts,
    LiveWarmUp,
    LiveWindowTimeEstimate,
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

    /// The pictures a second over the last [`LiveRateMeter::SPAN`], once
    /// there are two.
    pub rate: Option<f64>,

    /// The maps that came after their time, this one counted.
    pub late: usize,

    /// This map's latency: from its frame's capture to its time.
    pub latency: Duration,
}

/// Where a live run's pictures go: a preview window, or a test's record.
pub trait LiveDepthSink {
    /// Shows `picture`, a frame's depth (with the frame, by the view), at
    /// `at`, the run's `status` so far: a window waits until then, handling
    /// its events, and draws it; a record may take it at once.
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
        at: Instant,
        status: &LiveDepthStatus,
    ) -> BunsenResult<LiveDepthControl>;

    /// Keeps the sink responsive while no picture has come: a window handles
    /// its events.
    ///
    /// # Returns
    /// Whether the run goes on, as [`try_show`](Self::try_show)'s.
    ///
    /// # Errors
    /// The sink's own.
    fn try_poll(&mut self) -> BunsenResult<LiveDepthControl>;
}

/// A picture on its way to the display: a map's, its frame's stamp, and
/// when it was ready.
struct LivePicture {
    picture: RgbImage,
    stamp: LiveFrameStamp,
    arrived: Instant,
}

/// The sampler's progress, as its thread last left it.
#[derive(Clone, Copy, Debug, Default)]
struct SamplerProgress {
    counts: LiveSamplerCounts,
    window_time: Option<Duration>,
}

/// A frame source of one frame, repeated: the warm-up's.
struct RepeatedFrame {
    frame: RgbImage,
    left: usize,
}

impl Iterator for RepeatedFrame {
    type Item = BunsenResult<RgbImage>;

    fn next(&mut self) -> Option<Self::Item> {
        self.left = self.left.checked_sub(1)?;
        Some(Ok(self.frame.clone()))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left, Some(self.left))
    }
}

impl ImageFrameSource for RepeatedFrame {}

/// `mutex`'s value, through a poisoned lock too: its updates are whole.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A live run: a video depth model over a live source's frames, paced, each
/// depth map shown on a [`LiveDepthSink`] at its frame's capture time plus
/// one delay, in three threads and the caller's.
///
/// - **The warm-up** (`[lp_warmup]`): the processor takes the source's first
///   frame and runs a block's frames (W: a window's new frames, 22, which the
///   windowed driver runs as one full window with its fill; streaming, 1), the
///   frame repeated, twice: the first run compiles the kernels, its output
///   discarded; the second, warm, is timed as D0, the window processing time
///   the pacing starts from ([`LiveWarmUp`]).
/// - **The sampler** thread
///   ([`LivePacedSampler::run`](crate::video::LivePacedSampler::run)): the
///   source's newest frame (kept by the [`LiveFrameReader`]) every D/W, at most
///   [`max_rate`](Self::max_rate) a second (`--fps`), into blocks of W frames
///   (a window's new frames; 1 streaming), each frame stamped with its capture
///   offset; a full block waits for the processor's request.
/// - **The processor** thread: the model's driver (windowed or streaming,
///   [`VideoDepthMode::try_estimate`]) over the blocks ([`LiveBlockFrames`]),
///   which time its run over each block for D; each map paired with its frame's
///   stamp (and frame, for the [`Dual`](LiveDepthView::Dual) view), composed
///   ([`LiveDepthView::try_compose`]) and sent to the display.
/// - **The display**, on the caller's thread: each picture at its capture time
///   plus the delay L ([`LivePresentationClock`]), a late one at once; between
///   pictures, the sink is polled, so a window stays responsive.
///
/// A frame's map is shown about 2D after its capture, plus the windowed
/// driver's lag of 8 frames: 2D + 8·D/W while the model's rate W/D binds;
/// W·interval + D + 8·interval while `--fps` does (its interval `1/fps`
/// longer than D/W). Streaming is W = 1 (`[lp_streaming]`): 2D.
///
/// Every time is the [`clock`](Self::clock)'s.
#[derive(Clone)]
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

    /// The most frames sampled a second (`--fps`); none for the model's
    /// rate alone.
    pub max_rate: Option<f64>,

    /// The clock the pacing reads and waits on.
    pub clock: Arc<dyn LiveClock>,
}

impl LiveDepthRun<'_> {
    /// How often the run logs its progress, under `-v`.
    pub const LOG_EVERY: Duration = Duration::from_secs(5);
    /// The longest the display waits for a picture before it polls the sink.
    pub const POLL: Duration = Duration::from_millis(10);
    /// The processor thread's name.
    pub const PROCESSOR_THREAD: &'static str = "bunsen-live-processor";
    /// The sampler thread's name.
    pub const SAMPLER_THREAD: &'static str = "bunsen-live-sampler";

    /// Runs the model over `reader`'s frames, showing each depth map on
    /// `sink`, until the sink stops the run, the reader's slot closes (a
    /// Ctrl-C), or the source ends (every frame sampled is shown); then
    /// joins the sampler and processor threads, stops the reader (its source
    /// dropped and its thread joined), and reports.
    ///
    /// Once stopped, no map is shown. A frame's error after the stop is the
    /// stop's (a camera's `ffmpeg` gets the terminal's Ctrl-C too), and ends
    /// the run cleanly.
    ///
    /// # Errors
    /// - [`Unsupported`](bunsen::errors::BunsenErrorCategory::Unsupported) for
    ///   a model of single images;
    /// - [`VideoDepthMode::try_live_block_shape`]'s and the driver's
    ///   ([`VideoDepthMode::try_estimate`]): up front, and a frame's before the
    ///   stop (the source's, the model's);
    /// - the picture's ([`LiveDepthView::try_compose`]); the sink's;
    /// - [`Sys`](bunsen::errors::BunsenErrorCategory::Sys) for a thread that
    ///   does not start;
    ///   [`Invariant`](bunsen::errors::BunsenErrorCategory::Invariant) for one
    ///   that panics.
    ///
    /// The threads are joined and the reader stopped on every path.
    pub fn try_run(
        &self,
        reader: LiveFrameReader,
        sink: &mut dyn LiveDepthSink,
    ) -> BunsenResult<LiveDepthReport> {
        let run = self.try_run_threads(reader.slot(), sink);
        let frames = reader.stop();
        let mut report = run?;
        report.frames = frames;
        log::info!(
            "stopped: {report}; camera: {} frames read, {} sampled, {} dropped",
            frames.posted,
            frames.taken,
            frames.dropped,
        );
        Ok(report)
    }

    /// The run's threads over `slot`, the display on this one, as
    /// [`try_run`](Self::try_run) says.
    fn try_run_threads(
        &self,
        slot: &Arc<LiveFrameSlot>,
        sink: &mut dyn LiveDepthSink,
    ) -> BunsenResult<LiveDepthReport> {
        let kind = self.card.try_depth()?.kind;
        let window = self.model.dense_frames().ok_or_else(|| {
            BunsenError::unsupported(
                "a live run needs a video depth model, of clips of frames; this one takes \
                 single images",
            )
        })?;
        let shape = self.mode.try_live_block_shape(window)?;
        let (mut frames, handoff) = LiveBlockFrames::new(self.clock.clone());
        if self.view.shows_frames() {
            frames.keep_frames();
        }
        let handed = frames.handed();
        let progress = Mutex::new(SamplerProgress::default());
        let (start_sender, start) = channel::<LivePacedSampler<RgbImage>>();
        let (picture_sender, pictures) = channel::<LivePicture>();
        thread::scope(|scope| {
            let sampler = thread::Builder::new()
                .name(Self::SAMPLER_THREAD.to_string())
                .spawn_scoped(scope, {
                    let (slot, clock, progress) = (slot.clone(), self.clock.clone(), &progress);
                    move || {
                        // No sampler comes when the processor stops first.
                        let sampler = start.recv().ok()?;
                        Some(sampler.run(&slot, handoff, clock.as_ref(), |sampler| {
                            *lock(progress) = SamplerProgress {
                                counts: sampler.counts(),
                                window_time: Some(sampler.window_time().estimate()),
                            };
                        }))
                    }
                })
                .or_category(BunsenErrorCategory::Sys, "starting the live sampler thread")?;
            let processor = thread::Builder::new()
                .name(Self::PROCESSOR_THREAD.to_string())
                .spawn_scoped(scope, {
                    let slot = slot.clone();
                    move || {
                        let processed = self.try_process(
                            &slot,
                            frames,
                            shape,
                            kind,
                            start_sender,
                            picture_sender,
                        );
                        if processed.is_err() {
                            slot.close();
                        }
                        processed
                    }
                })
                .or_category(
                    BunsenErrorCategory::Sys,
                    "starting the live processor thread",
                )?;
            let displayed = self.try_display(slot, pictures, sink, &handed, &progress);
            if displayed.is_err() {
                slot.close();
            }
            let processed = processor.join();
            let sampled = sampler.join();
            let mut report = displayed?;
            report.warm_up = processed.map_err(|_| {
                BunsenError::invariant(format!("the {} thread panicked", Self::PROCESSOR_THREAD))
            })??;
            let sampled = sampled.map_err(|_| {
                BunsenError::invariant(format!("the {} thread panicked", Self::SAMPLER_THREAD))
            })?;
            if let Some(sampled) = sampled {
                let taken = handed.total();
                report.window_time = Some(sampled.window_time);
                report.flow = LiveFlowCounts {
                    sampled: sampled.counts.sampled + sampled.counts.resampled,
                    taken,
                    resampled: sampled.counts.resampled,
                    left: (sampled.frames_sent + sampled.frames_unsent).saturating_sub(taken),
                };
            }
            Ok(report)
        })
    }

    /// The processor thread: the warm-up on `slot`'s first frame, then the
    /// sampler started (`start`), and the driver over `frames`, each map's
    /// picture sent to the display (`pictures`), until the stop, the
    /// frames' end, or the display's.
    ///
    /// # Returns
    /// The warm-up, once run.
    fn try_process(
        &self,
        slot: &LiveFrameSlot,
        frames: LiveBlockFrames,
        shape: LiveBlockShape,
        kind: DepthKind,
        start: Sender<LivePacedSampler<RgbImage>>,
        pictures: Sender<LivePicture>,
    ) -> BunsenResult<Option<LiveWarmUp>> {
        let first = match slot.take() {
            Some(Ok(frame)) => frame,
            Some(Err(e)) if !slot.is_closed() => return Err(e),
            _ => return Ok(None),
        };
        let warm_up = self.try_warm_up(&first, shape.frames)?;
        log::info!(
            "warm-up: a block of the first camera frame ({} frames), run twice: {:.2?} cold, \
             then D0 {:.2?}",
            shape.frames,
            warm_up.cold,
            warm_up.window_time,
        );
        if slot.is_closed() {
            return Ok(Some(warm_up));
        }
        let sampler = LivePacedSampler::new(
            shape,
            self.max_rate,
            LiveWindowTimeEstimate::new(warm_up.window_time),
            self.clock.now(),
        );
        start.send(sampler).map_err(|_| {
            BunsenError::invariant(format!("the {} thread is gone", Self::SAMPLER_THREAD))
        })?;
        let handed = frames.handed();
        let maps =
            self.mode
                .try_estimate(self.model, self.card, frames, self.device, self.frame_chunk)?;
        for map in maps {
            if slot.is_closed() {
                break;
            }
            let map = match map {
                Ok(map) => map,
                // The stop came while the frame was sampled.
                Err(e) if slot.is_closed() => {
                    log::debug!("after the stop: {e}");
                    break;
                }
                Err(e) => return Err(e),
            };
            let frame = handed.pop().ok_or_else(|| {
                BunsenError::invariant("a depth map of no frame handed to the driver")
            })?;
            let picture = self.view.try_compose(frame.frame.as_ref(), &map, kind)?;
            let picture = LivePicture {
                picture,
                stamp: frame.stamp,
                arrived: self.clock.now(),
            };
            if pictures.send(picture).is_err() {
                break;
            }
        }
        Ok(Some(warm_up))
    }

    /// The warm-up: `frames` copies of `frame` through the driver, twice,
    /// the second timed: one window's run, or one frame's.
    fn try_warm_up(
        &self,
        frame: &RgbImage,
        frames: usize,
    ) -> BunsenResult<LiveWarmUp> {
        let run = || -> BunsenResult<Duration> {
            let started = self.clock.now();
            let source = RepeatedFrame {
                frame: frame.clone(),
                left: frames,
            };
            let maps = self.mode.try_estimate(
                self.model,
                self.card,
                source,
                self.device,
                self.frame_chunk,
            )?;
            for map in maps {
                map?;
            }
            Ok(self.clock.now().saturating_duration_since(started))
        };
        let cold = run()?;
        let window_time = run()?;
        Ok(LiveWarmUp { cold, window_time })
    }

    /// The display, on the caller's thread: each picture from `pictures` on
    /// `sink` at its time, the sink polled between them, until the stop (the
    /// sink's, or `slot` closed) or the processor's end; the span's report
    /// logged every [`LOG_EVERY`](Self::LOG_EVERY).
    ///
    /// # Returns
    /// The run's report, but for the warm-up and the sampler's.
    fn try_display(
        &self,
        slot: &LiveFrameSlot,
        pictures: Receiver<LivePicture>,
        sink: &mut dyn LiveDepthSink,
        handed: &LiveHandedFrames,
        progress: &Mutex<SamplerProgress>,
    ) -> BunsenResult<LiveDepthReport> {
        let mut presentation = LivePresentationClock::new();
        let mut meter = LiveRateMeter::default();
        let mut run = LiveSpan::default();
        let mut span = LiveSpan::default();
        let mut last_shown = None;
        let mut logged = self.clock.now();
        loop {
            if slot.is_closed() {
                break;
            }
            let control = match pictures.recv_timeout(Self::POLL) {
                Ok(LivePicture {
                    picture,
                    stamp,
                    arrived,
                }) => {
                    let show = presentation.schedule(&stamp, arrived);
                    meter.tick(show.at);
                    let status = LiveDepthStatus {
                        shown: run.report.shown + 1,
                        rate: meter.rate(),
                        late: presentation.late(),
                        latency: show.latency,
                    };
                    let control = sink.try_show(&picture, show.at, &status)?;
                    let shown_at = self.clock.now().max(show.at);
                    let interval = last_shown.map(|last| shown_at.saturating_duration_since(last));
                    let latency = shown_at.saturating_duration_since(stamp.captured_at());
                    for span in [&mut run, &mut span] {
                        span.observe(shown_at, interval, latency, show.late);
                    }
                    last_shown = Some(shown_at);
                    control
                }
                Err(RecvTimeoutError::Timeout) => sink.try_poll()?,
                Err(RecvTimeoutError::Disconnected) => break,
            };
            if control == LiveDepthControl::Stop {
                slot.close();
                break;
            }
            let now = self.clock.now();
            if now.saturating_duration_since(logged) >= Self::LOG_EVERY {
                logged = now;
                let report = span.report(&presentation, handed, progress);
                // Nothing to log while the warm-up runs.
                if report.window_time.is_some() {
                    log::info!("{report}");
                }
                span = LiveSpan::default();
            }
        }
        Ok(run.report(&presentation, handed, progress))
    }
}

/// The display's measures over a span: the whole run, or since the last
/// log.
#[derive(Clone, Copy, Debug, Default)]
struct LiveSpan {
    report: LiveDepthReport,
    first: Option<Instant>,
}

impl LiveSpan {
    /// Counts a map shown at `shown_at`, `interval` after the one before,
    /// `latency` after its capture; `late` when it came after its time.
    fn observe(
        &mut self,
        shown_at: Instant,
        interval: Option<Duration>,
        latency: Duration,
        late: bool,
    ) {
        let report = &mut self.report;
        report.shown += 1;
        report.late += usize::from(late);
        if let Some(interval) = interval {
            report.interval.observe(interval);
        }
        report.latency.observe(latency);
        let first = *self.first.get_or_insert(shown_at);
        report.seconds = shown_at.saturating_duration_since(first).as_secs_f64();
    }

    /// The span's report, with the run's estimates and frames' flow now:
    /// the frames in flight as left.
    fn report(
        &self,
        presentation: &LivePresentationClock,
        handed: &LiveHandedFrames,
        progress: &Mutex<SamplerProgress>,
    ) -> LiveDepthReport {
        let SamplerProgress {
            counts,
            window_time,
        } = *lock(progress);
        let taken = handed.total();
        LiveDepthReport {
            window_time,
            delay: presentation.delay(),
            flow: LiveFlowCounts {
                sampled: counts.sampled + counts.resampled,
                taken,
                resampled: counts.resampled,
                left: counts.sampled.saturating_sub(taken),
            },
            ..self.report
        }
    }
}
