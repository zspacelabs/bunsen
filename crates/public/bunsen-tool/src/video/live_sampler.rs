//! [`LivePacedSampler`]: when a live run samples, into stamped blocks.

use std::time::{
    Duration,
    Instant,
};

use bunsen::{
    errors::BunsenResult,
    kits::images::depth::driver::video::VideoDepthConfig,
};
use serde::Serialize;

use crate::video::{
    LiveBlockHandoff,
    LiveClock,
    LiveWindowTimeEstimate,
    NewestFrameSlot,
};

/// How a live run's sampled frames group into blocks, a block per run of the
/// processor: the first block's frames, each later block's (W, a window's
/// new frames), and the frames the driver's output lags its input by (the
/// windowed driver's blend shift).
///
/// - Windowed: the first block is the model's window (32), each later one a
///   window's step (22); a window's last `blend` frames (8) come out after the
///   next window has run.
/// - Streaming: a frame a block, and no lag.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct LiveBlockShape {
    /// The first block's frames.
    pub first_frames: usize,

    /// Each later block's frames.
    pub frames: usize,

    /// The frames the driver's output lags its input by.
    pub shift: usize,
}

impl LiveBlockShape {
    /// The blocks of the windowed driver over a model's `window` frames, by
    /// `config`'s schedule: `window` first, then `config.step(window)` each,
    /// shifted by `config.blend`.
    ///
    /// # Errors
    /// [`VideoDepthConfig::try_validate`]'s for the window.
    pub fn try_windowed(
        window: usize,
        config: &VideoDepthConfig,
    ) -> BunsenResult<Self> {
        config.try_validate(window)?;
        Ok(Self {
            first_frames: window,
            frames: config.step(window),
            shift: config.blend,
        })
    }

    /// The blocks of the streaming driver: a frame each, no lag.
    pub fn streaming() -> Self {
        Self {
            first_frames: 1,
            frames: 1,
            shift: 0,
        }
    }

    /// The frames of block `index`.
    pub fn block_frames(
        &self,
        index: usize,
    ) -> usize {
        if index == 0 {
            self.first_frames
        } else {
            self.frames
        }
    }

    /// The delay L that shows a block's frames on time, every frame the same:
    /// the block's span, its `frames` each `interval` apart; the processor's
    /// run, `window_time` (D); and the driver's lag, `shift` frames of the
    /// interval. With the interval D/W: 2D, plus the windowed driver's blend
    /// shift of 8·D/W.
    pub fn delay(
        &self,
        frames: usize,
        interval: Duration,
        window_time: Duration,
    ) -> Duration {
        interval * count_u32(frames + self.shift) + window_time
    }
}

/// A count of frames as a [`Duration`] multiplier.
fn count_u32(count: usize) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX)
}

/// A block of sampled frames, as the sampler planned it: its place, its
/// start, its pace, and the delay its frames are shown at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveBlockStamp {
    /// The block's index: 0 the first.
    pub index: usize,

    /// When its first frame was sampled.
    pub start: Instant,

    /// Its frames, as planned (a block cut off by the end has fewer).
    pub frames: usize,

    /// The time between its samples: D/W, or `1/--fps` when that is longer.
    pub interval: Duration,

    /// The window processing time D the block was paced by.
    pub window_time: Duration,

    /// The delay L that shows its frames on time
    /// ([`LiveBlockShape::delay`]).
    pub delay: Duration,
}

/// A sampled frame's stamp: its block, and its capture time as an offset
/// from the block's start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveFrameStamp {
    /// The frame's block.
    pub block: LiveBlockStamp,

    /// The frame's place in its block.
    pub position: usize,

    /// When it was sampled, from its block's start.
    pub offset: Duration,
}

impl LiveFrameStamp {
    /// When it was sampled.
    pub fn captured_at(&self) -> Instant {
        self.block.start + self.offset
    }
}

/// A sampled frame and its stamp.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveStampedFrame<T> {
    /// The stamp.
    pub stamp: LiveFrameStamp,

    /// The frame.
    pub frame: T,
}

/// A block of sampled frames, in order, as the sampler hands it over.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveCaptureBlock<T> {
    /// The block's stamp.
    pub stamp: LiveBlockStamp,

    /// Its frames, each with its stamp.
    pub frames: Vec<LiveStampedFrame<T>>,
}

/// What a [`LivePacedSampler`] does next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiveSamplerStep {
    /// Sample the newest frame at this time: its block's next.
    SampleAt(Instant),

    /// The block is full: hand it over at the processor's request. While the
    /// processor is busy, the sampler pauses; when the request comes, the
    /// newest frame, when newer than the block's last, takes its place
    /// ([`LivePacedSampler::sample`]).
    HandOver,
}

/// A [`LivePacedSampler`]'s counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct LiveSamplerCounts {
    /// The frames sampled into blocks.
    pub sampled: usize,

    /// The blocks' last frames resampled at a late hand-over (each replaced
    /// a sampled frame).
    pub resampled: usize,

    /// The blocks handed over.
    pub blocks: usize,
}

/// What a sampler thread's loop ([`LivePacedSampler::run`]) did: the
/// sampler's counts and estimate at its end, and where its frames went.
///
/// Every frame sampled into a block is in a block sent or not:
/// `counts.sampled == frames_sent + frames_unsent` (a resample replaces a
/// frame in its block).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct LiveSamplerReport {
    /// The sampler's counts.
    pub counts: LiveSamplerCounts,

    /// The window processing time D at the end.
    pub window_time: Duration,

    /// The frames of the blocks sent to the processor.
    pub frames_sent: usize,

    /// The frames of the blocks never sent: the block in hand at a stop, or a
    /// block the processor was gone for.
    pub frames_unsent: usize,
}

/// The plan of the block being sampled.
#[derive(Clone, Copy, Debug)]
struct BlockPlan {
    index: usize,
    frames: usize,
    interval: Duration,
    window_time: Duration,
    delay: Duration,
}

/// The paced sampler's logic, apart from its thread and its clock: when to
/// take the newest camera frame, and the stamped blocks of W frames it
/// hands the processor.
///
/// - **Pace:** a block's frames are sampled every D/W (W its frames, D the
///   window processing time at its start), or every `1/max_rate` (`--fps`) when
///   that is longer: a block spans D, the time the processor takes over the
///   block before it. The times are a grid from the block's first sample; with
///   a `max_rate`, no two samples are closer than `1/max_rate`, however late a
///   sample is taken.
/// - **Blocks:** W frames ([`LiveBlockShape`]: 32 then 22 windowed, 1
///   streaming), each stamped with its offset from the block's first sample.
/// - **Hold:** a full block waits for the processor's request
///   ([`LiveSamplerStep::HandOver`]): at most one block waits, and nothing is
///   sampled meanwhile. A request that comes late gets the block with its last
///   frame resampled to the newest ([`sample`](Self::sample) on a full block),
///   and its measured time raises D ([`LiveWindowTimeEstimate`]), so the next
///   blocks sample sparser.
///
/// The caller owns the time and the threads. A sampler thread's loop, over
/// a camera's [`LiveFrameSlot`](crate::video::LiveFrameSlot) and a
/// [`LiveBlockHandoff`](crate::video::LiveBlockHandoff), on a
/// [`LiveClock`](crate::video::LiveClock):
///
/// 1. At [`SampleAt`](LiveSamplerStep::SampleAt): sleep until its time, take
///    the slot's newest frame (a wait for one when none is new), and pass it to
///    [`sample`](Self::sample) with the time it was taken.
/// 2. At [`HandOver`](LiveSamplerStep::HandOver): take the processor's request
///    when one waits; otherwise wait for it, then pass the slot's newest frame,
///    when one is new ([`try_take`](crate::video::NewestFrameSlot::try_take)),
///    to [`sample`](Self::sample), in the last frame's place. Send the block
///    from [`hand_over`](Self::hand_over), given the request's measured time.
/// 3. At the camera's end, send what [`finish`](Self::finish) leaves, and the
///    camera's error if it ended on one; at a stop, send nothing more.
///
/// [`run`](Self::run) is that loop.
#[derive(Clone, Debug)]
pub struct LivePacedSampler<T> {
    shape: LiveBlockShape,
    min_interval: Option<Duration>,
    window_time: LiveWindowTimeEstimate,
    plan: BlockPlan,
    frames: Vec<(T, Instant)>,
    next_at: Instant,
    counts: LiveSamplerCounts,
}

impl<T> LivePacedSampler<T> {
    /// A sampler of blocks of `shape`, at most `max_rate` frames a second
    /// (`--fps`), paced by `window_time` (seeded by the warm-up's D0); its
    /// first sample due at `start`.
    pub fn new(
        shape: LiveBlockShape,
        max_rate: Option<f64>,
        window_time: LiveWindowTimeEstimate,
        start: Instant,
    ) -> Self {
        let min_interval = max_rate
            .filter(|rate| rate.is_finite() && *rate > 0.0)
            .map(|rate| Duration::from_secs_f64(1.0 / rate));
        let mut sampler = Self {
            shape,
            min_interval,
            window_time,
            plan: BlockPlan {
                index: 0,
                frames: 0,
                interval: Duration::ZERO,
                window_time: Duration::ZERO,
                delay: Duration::ZERO,
            },
            frames: Vec::new(),
            next_at: start,
            counts: LiveSamplerCounts::default(),
        };
        sampler.plan = sampler.plan_block(0);
        sampler
    }

    /// The plan of block `index`, by the estimate now.
    fn plan_block(
        &self,
        index: usize,
    ) -> BlockPlan {
        let frames = self.shape.block_frames(index).max(1);
        let window_time = self.window_time.estimate();
        let interval = (window_time / count_u32(frames)).max(self.min_interval.unwrap_or_default());
        BlockPlan {
            index,
            frames,
            interval,
            window_time,
            delay: self.shape.delay(frames, interval, window_time),
        }
    }

    /// The blocks' shape.
    pub fn shape(&self) -> LiveBlockShape {
        self.shape
    }

    /// The window processing time estimate.
    pub fn window_time(&self) -> &LiveWindowTimeEstimate {
        &self.window_time
    }

    /// The counts so far.
    pub fn counts(&self) -> LiveSamplerCounts {
        self.counts
    }

    /// The time between the current block's samples.
    pub fn interval(&self) -> Duration {
        self.plan.interval
    }

    /// The current block's frames sampled so far.
    pub fn block_len(&self) -> usize {
        self.frames.len()
    }

    /// What to do next: sample at a time, or hand the full block over.
    pub fn next_step(&self) -> LiveSamplerStep {
        if self.frames.len() >= self.plan.frames {
            LiveSamplerStep::HandOver
        } else {
            LiveSamplerStep::SampleAt(self.next_at)
        }
    }

    /// Takes `frame`, sampled at `at`: the block's next frame; or, on a full
    /// block (the processor's request came late), the newest in its last
    /// frame's place, the frame it replaces dropped.
    pub fn sample(
        &mut self,
        frame: T,
        at: Instant,
    ) {
        if self.frames.len() >= self.plan.frames {
            if let Some(last) = self.frames.last_mut() {
                *last = (frame, at);
            }
            self.counts.resampled += 1;
            return;
        }
        self.frames.push((frame, at));
        self.counts.sampled += 1;
        let start = self.frames[0].1;
        let grid = start + self.plan.interval * count_u32(self.frames.len());
        self.next_at = match self.min_interval {
            Some(min) => grid.max(at + min),
            None => grid,
        };
    }

    /// Hands the full block over, at the processor's request; plans the next
    /// block, paced by the estimate after `measured`, the processor's time
    /// over the block before (none for the first request).
    ///
    /// # Returns
    /// The block, stamped; `None` while it is not full (nothing changes).
    pub fn hand_over(
        &mut self,
        measured: Option<Duration>,
    ) -> Option<LiveCaptureBlock<T>> {
        if self.frames.len() < self.plan.frames {
            return None;
        }
        if let Some(measured) = measured {
            self.window_time.observe(measured);
        }
        let block = self.take_block();
        self.plan = self.plan_block(self.plan.index + 1);
        if let Some(last) = block.frames.last() {
            self.next_at = last.stamp.captured_at() + self.plan.interval;
        }
        self.counts.blocks += 1;
        Some(block)
    }

    /// The block sampled so far, cut off: the frames left at the end.
    ///
    /// # Returns
    /// The block, stamped; `None` when it has no frame.
    pub fn finish(mut self) -> Option<LiveCaptureBlock<T>> {
        (!self.frames.is_empty()).then(|| self.take_block())
    }

    /// The sampler thread's loop, as the type's docs list it: the newest of
    /// `slot`'s frames sampled on `clock`, into blocks sent through
    /// `handoff` at the processor's requests; `on_step` called with the
    /// sampler after each sample and hand-over (a run's progress).
    ///
    /// It ends:
    /// - at the camera's end (`slot` ended and spent): the block in hand is
    ///   sent, cut off;
    /// - at the camera's error: the block in hand is sent, then the error;
    /// - at a stop (`slot` closed): nothing more is sent, and the block in hand
    ///   is dropped; a block full and waiting for a request is dropped at the
    ///   request;
    /// - when the processor is gone (no request comes, or a send fails).
    ///
    /// The hand-over ends with the loop: the frames end after the blocks
    /// sent.
    pub fn run(
        mut self,
        slot: &NewestFrameSlot<BunsenResult<T>>,
        mut handoff: LiveBlockHandoff<T>,
        clock: &dyn LiveClock,
        mut on_step: impl FnMut(&Self),
    ) -> LiveSamplerReport {
        let mut frames_unsent = 0;
        let mut error = None;
        loop {
            match self.next_step() {
                LiveSamplerStep::SampleAt(at) => {
                    clock.sleep_until(at);
                    match slot.take() {
                        Some(Ok(frame)) => self.sample(frame, clock.now()),
                        Some(Err(e)) => error = Some(e),
                        None => break,
                    }
                }
                LiveSamplerStep::HandOver => {
                    let request = match handoff.try_request() {
                        Some(request) => request,
                        None => {
                            let Some(request) = handoff.wait_request() else {
                                break;
                            };
                            // A late request: the newest frame, if newer,
                            // in the last one's place.
                            match slot.try_take() {
                                Some(Ok(frame)) => self.sample(frame, clock.now()),
                                Some(Err(e)) => error = Some(e),
                                None => {}
                            }
                            request
                        }
                    };
                    if slot.is_closed() {
                        break;
                    }
                    if let Some(block) = self.hand_over(request.measured) {
                        let frames = block.frames.len();
                        if !handoff.send(Ok(block)) {
                            frames_unsent += frames;
                            break;
                        }
                    }
                }
            }
            on_step(&self);
            if error.is_some() {
                break;
            }
        }
        let counts = self.counts();
        let window_time = self.window_time().estimate();
        let stopped = slot.is_closed();
        if let Some(block) = self.finish() {
            let frames = block.frames.len();
            if stopped || !handoff.send(Ok(block)) {
                frames_unsent += frames;
            }
        }
        if let Some(e) = error
            && !stopped
        {
            handoff.send(Err(e));
        }
        handoff.end();
        LiveSamplerReport {
            counts,
            window_time,
            frames_sent: handoff.frames_sent(),
            frames_unsent,
        }
    }

    /// The block's frames, stamped, taken.
    fn take_block(&mut self) -> LiveCaptureBlock<T> {
        let frames = std::mem::take(&mut self.frames);
        let BlockPlan {
            index,
            frames: planned,
            interval,
            window_time,
            delay,
        } = self.plan;
        let start = frames.first().map_or(self.next_at, |(_, at)| *at);
        let stamp = LiveBlockStamp {
            index,
            start,
            frames: planned,
            interval,
            window_time,
            delay,
        };
        LiveCaptureBlock {
            stamp,
            frames: frames
                .into_iter()
                .enumerate()
                .map(|(position, (frame, at))| LiveStampedFrame {
                    stamp: LiveFrameStamp {
                        block: stamp,
                        position,
                        offset: at.saturating_duration_since(start),
                    },
                    frame,
                })
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    fn windowed() -> LiveBlockShape {
        LiveBlockShape::try_windowed(32, &VideoDepthConfig::new()).unwrap()
    }

    /// The shapes: windowed 32, then 22, shifted 8; streaming 1, unshifted;
    /// a window the schedule does not fit is refused.
    #[test]
    fn test_shapes() {
        let shape = windowed();
        assert_eq!(
            (shape.block_frames(0), shape.block_frames(1), shape.shift),
            (32, 22, 8)
        );
        let streaming = LiveBlockShape::streaming();
        assert_eq!(
            (streaming.block_frames(0), streaming.block_frames(5)),
            (1, 1)
        );
        assert!(LiveBlockShape::try_windowed(8, &VideoDepthConfig::new()).is_err());
        // L = 2D + 8·D/W at the interval D/W.
        assert_eq!(shape.delay(22, ms(100), ms(2200)), ms(4400 + 800));
        assert_eq!(streaming.delay(1, ms(500), ms(500)), ms(1000));
    }

    /// The cap holds however late a sample is taken (a camera slower than
    /// the grid): the next sample is `1/fps` after it, not on the grid.
    #[test]
    fn test_fps_cap_after_a_late_sample() {
        let start = Instant::now();
        let mut sampler = LivePacedSampler::new(
            LiveBlockShape::streaming(),
            Some(10.0),
            LiveWindowTimeEstimate::new(ms(10)),
            start,
        );
        let mut sampler32 = LivePacedSampler::new(
            windowed(),
            Some(10.0),
            LiveWindowTimeEstimate::new(ms(10)),
            start,
        );
        sampler32.sample(0, start);
        assert_eq!(
            sampler32.next_step(),
            LiveSamplerStep::SampleAt(start + ms(100))
        );
        sampler32.sample(1, start + ms(170));
        assert_eq!(
            sampler32.next_step(),
            LiveSamplerStep::SampleAt(start + ms(270))
        );
        sampler.sample(0, start + ms(40));
        assert_eq!(sampler.next_step(), LiveSamplerStep::HandOver);
        sampler.hand_over(None).unwrap();
        assert_eq!(
            sampler.next_step(),
            LiveSamplerStep::SampleAt(start + ms(140))
        );
    }

    /// The first block is the window, W = 32, D/32 apart; the second starts
    /// D/22 after its last frame; the block is handed over only when full.
    #[test]
    fn test_first_block_is_the_window() {
        let start = Instant::now();
        let d = ms(3200);
        let mut sampler =
            LivePacedSampler::new(windowed(), None, LiveWindowTimeEstimate::new(d), start);
        assert_eq!(sampler.interval(), ms(100));
        for i in 0..32u32 {
            assert_eq!(
                sampler.next_step(),
                LiveSamplerStep::SampleAt(start + ms(100) * i)
            );
            assert!(sampler.hand_over(None).is_none());
            sampler.sample(i, start + ms(100) * i);
        }
        assert_eq!(sampler.next_step(), LiveSamplerStep::HandOver);
        let block = sampler.hand_over(None).unwrap();
        assert_eq!(block.frames.len(), 32);
        assert_eq!(block.frames[31].stamp.offset, ms(3100));
        let interval = d / 22;
        assert_eq!(sampler.interval(), interval);
        assert_eq!(
            sampler.next_step(),
            LiveSamplerStep::SampleAt(start + ms(3100) + interval)
        );
        sampler.sample(32, start + ms(3100) + interval);
        let last = sampler.finish().unwrap();
        assert_eq!((last.stamp.index, last.stamp.frames), (1, 22));
        assert_eq!(last.frames.len(), 1);
        assert_eq!(last.frames[0].stamp.offset, Duration::ZERO);
    }

    /// A late request on a full block with no newer frame hands it over as
    /// it is; with one, the newest replaces the last.
    #[test]
    fn test_late_hand_over_keeps_or_resamples() {
        let start = Instant::now();
        let mut sampler = LivePacedSampler::new(
            LiveBlockShape::streaming(),
            None,
            LiveWindowTimeEstimate::new(ms(100)),
            start,
        );
        sampler.sample("a", start);
        let block = sampler.hand_over(None).unwrap();
        assert_eq!(block.frames[0].frame, "a");
        sampler.sample("b", start + ms(100));
        sampler.sample("c", start + ms(180));
        let block = sampler.hand_over(Some(ms(180))).unwrap();
        assert_eq!(block.frames.len(), 1);
        assert_eq!(block.frames[0].frame, "c");
        assert_eq!(block.stamp.start, start + ms(180));
        assert_eq!(sampler.window_time().estimate(), ms(140));
        assert_eq!(
            sampler.counts(),
            LiveSamplerCounts {
                sampled: 2,
                resampled: 1,
                blocks: 2,
            }
        );
    }
}
