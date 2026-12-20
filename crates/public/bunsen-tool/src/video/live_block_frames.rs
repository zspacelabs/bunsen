//! [`LiveBlockFrames`]: the sampler's blocks as a driver's frame source.

use std::{
    collections::VecDeque,
    sync::{
        Arc,
        Mutex,
        MutexGuard,
        PoisonError,
        mpsc::{
            Receiver,
            Sender,
            channel,
        },
    },
    time::{
        Duration,
        Instant,
    },
};

use bunsen::{
    errors::BunsenResult,
    kits::images::support::frames::ImageFrameSource,
};
use image::RgbImage;

use crate::video::{
    LiveCaptureBlock,
    LiveClock,
    LiveFrameStamp,
    LiveStampedFrame,
};

/// The processor's request for its next block, with its time over the block
/// before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveBlockRequest {
    /// The processor's time over the block before: from the driver taking
    /// its first frame to this request, the driver's next after its last;
    /// none for the first request.
    pub measured: Option<Duration>,
}

/// A block, or the error that ends the blocks (the camera's).
pub type LiveBlockItem<T> = BunsenResult<LiveCaptureBlock<T>>;

/// The sampler's end of the hand-over to a [`LiveBlockFrames`]: the
/// processor's requests in, the blocks out.
///
/// A block is sent at a request: at once when the request is waiting as the
/// block fills ([`try_request`](Self::try_request)); otherwise the sampler
/// holds its full block until the request comes
/// ([`wait_request`](Self::wait_request)). The blocks sent before an
/// [`end`](Self::end), or before the hand-over is dropped, are still
/// delivered.
#[derive(Debug)]
pub struct LiveBlockHandoff<T> {
    requests: Receiver<LiveBlockRequest>,
    blocks: Option<Sender<LiveBlockItem<T>>>,
    frames_sent: usize,
}

impl<T> LiveBlockHandoff<T> {
    /// The processor's waiting request, if one is.
    pub fn try_request(&self) -> Option<LiveBlockRequest> {
        self.requests.try_recv().ok()
    }

    /// Waits for the processor's next request.
    ///
    /// # Returns
    /// `None` once the processor is gone.
    pub fn wait_request(&self) -> Option<LiveBlockRequest> {
        self.requests.recv().ok()
    }

    /// Sends `item`: a block, or the error that ends the blocks.
    ///
    /// # Returns
    /// `false` once the processor is gone, or after the [`end`](Self::end):
    /// the item is dropped.
    pub fn send(
        &mut self,
        item: LiveBlockItem<T>,
    ) -> bool {
        let frames = item.as_ref().map_or(0, |block| block.frames.len());
        let sent = self
            .blocks
            .as_ref()
            .is_some_and(|blocks| blocks.send(item).is_ok());
        if sent {
            self.frames_sent += frames;
        }
        sent
    }

    /// The frames of the blocks sent so far: each one the driver took, or
    /// left unread at the end.
    pub fn frames_sent(&self) -> usize {
        self.frames_sent
    }

    /// Sends no more: the frames end after the blocks sent.
    pub fn end(&mut self) {
        self.blocks = None;
    }
}

/// A frame the driver took, for its depth map: its stamp, and the frame
/// itself when kept ([`LiveBlockFrames::keep_frames`]).
#[derive(Clone, Debug, PartialEq)]
pub struct LiveHandedFrame {
    /// The frame's stamp.
    pub stamp: LiveFrameStamp,

    /// The frame, when kept.
    pub frame: Option<RgbImage>,
}

/// The frames a [`LiveBlockFrames`] handed the driver and no one has
/// claimed, in order: each depth map's stamp (and frame).
///
/// A video depth driver yields one map per frame it took, in the frames'
/// order (the windowed driver's fill past the end is its own, never taken,
/// and its maps dropped), so the map yielded is the oldest frame here's:
/// [`pop`](Self::pop) one per map. The windowed driver's blend shift only
/// delays maps; it never reorders them.
#[derive(Clone, Debug, Default)]
pub struct LiveHandedFrames {
    state: Arc<Mutex<HandedState>>,
}

/// The state behind a [`LiveHandedFrames`]' lock.
#[derive(Debug, Default)]
struct HandedState {
    frames: VecDeque<LiveHandedFrame>,
    total: usize,
}

impl LiveHandedFrames {
    /// The state, through a poisoned lock too: each update is whole.
    fn lock(&self) -> MutexGuard<'_, HandedState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Keeps `frame`, the newest.
    fn push(
        &self,
        frame: LiveHandedFrame,
    ) {
        let mut state = self.lock();
        state.frames.push_back(frame);
        state.total += 1;
    }

    /// The oldest frame unclaimed: the next map's.
    pub fn pop(&self) -> Option<LiveHandedFrame> {
        self.lock().frames.pop_front()
    }

    /// The count of frames unclaimed.
    pub fn len(&self) -> usize {
        self.lock().frames.len()
    }

    /// Whether every frame is claimed.
    pub fn is_empty(&self) -> bool {
        self.lock().frames.is_empty()
    }

    /// The count of frames handed to the driver, claimed or not.
    pub fn total(&self) -> usize {
        self.lock().total
    }
}

/// The sampler's blocks as a video depth driver reads them: an
/// [`ImageFrameSource`] over the blocks of a [`LiveBlockHandoff`], each
/// frame's stamp kept for its map ([`LiveHandedFrames`]).
///
/// When the driver asks for a frame and the block in hand is spent, it
/// requests the next block ([`LiveBlockRequest`]) and waits for it. The
/// request carries the processor's time over the block spent: from the
/// driver taking its first frame (the block in hand) to this request. The
/// driver takes a block's frames as it needs them, runs, hands its maps on,
/// and asks again, so that time is the processor's run over the block: the
/// frames' eval transforms, the model, the stitching, the maps handed on;
/// never its wait for a block.
///
/// - Windowed: the driver takes 32 frames for its first window, then 22 for
///   each next one, running each window once it has them; with blocks of 32 and
///   then 22 frames, a block is a window, and its time the window's run. At the
///   end it fills the last window with its last frame (its own, not asked for),
///   so the last block's run ends no request and is not timed.
/// - Streaming: the driver takes a frame, runs it, and yields its map; with
///   blocks of one frame, a block's time is its frame's run.
///
/// It ends after an error block (yielded as an item), or when the sampler
/// sends no more and the blocks sent are spent.
#[derive(Debug)]
pub struct LiveBlockFrames {
    clock: Arc<dyn LiveClock>,
    requests: Sender<LiveBlockRequest>,
    blocks: Receiver<LiveBlockItem<RgbImage>>,
    block: VecDeque<LiveStampedFrame<RgbImage>>,
    started: Option<Instant>,
    handed: LiveHandedFrames,
    keeps_frames: bool,
    ended: bool,
}

impl LiveBlockFrames {
    /// The frames, timed by `clock`, and the sampler's end of their
    /// hand-over.
    pub fn new(clock: Arc<dyn LiveClock>) -> (Self, LiveBlockHandoff<RgbImage>) {
        let (request_sender, requests) = channel();
        let (block_sender, blocks) = channel();
        (
            Self {
                clock,
                requests: request_sender,
                blocks,
                block: VecDeque::new(),
                started: None,
                handed: LiveHandedFrames::default(),
                keeps_frames: false,
                ended: false,
            },
            LiveBlockHandoff {
                requests,
                blocks: Some(block_sender),
                frames_sent: 0,
            },
        )
    }

    /// The frames handed out and not yet claimed, each with its stamp.
    pub fn handed(&self) -> LiveHandedFrames {
        self.handed.clone()
    }

    /// Keeps each frame handed out with its stamp ([`LiveHandedFrame`]).
    pub fn keep_frames(&mut self) {
        self.keeps_frames = true;
    }

    /// Requests the next block, with the time over the one spent, and waits
    /// for it.
    ///
    /// # Returns
    /// `false` at the end: no block comes.
    fn try_next_block(&mut self) -> BunsenResult<bool> {
        let measured = self
            .started
            .take()
            .map(|started| self.clock.now().saturating_duration_since(started));
        // The sampler may be gone with blocks still sent: they are read.
        let _ = self.requests.send(LiveBlockRequest { measured });
        match self.blocks.recv() {
            Ok(block) => {
                let block = block?;
                self.started = Some(self.clock.now());
                self.block.extend(block.frames);
                Ok(true)
            }
            Err(_) => Ok(false),
        }
    }
}

impl Iterator for LiveBlockFrames {
    type Item = BunsenResult<RgbImage>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(LiveStampedFrame { stamp, frame }) = self.block.pop_front() {
                self.handed.push(LiveHandedFrame {
                    stamp,
                    frame: self.keeps_frames.then(|| frame.clone()),
                });
                return Some(Ok(frame));
            }
            if self.ended {
                return None;
            }
            match self.try_next_block() {
                Ok(true) => {}
                Ok(false) => {
                    self.ended = true;
                    return None;
                }
                Err(e) => {
                    self.ended = true;
                    return Some(Err(e));
                }
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.block.len(), None)
    }
}

impl ImageFrameSource for LiveBlockFrames {}

#[cfg(test)]
mod tests {
    use bunsen::{
        errors::{
            BunsenError,
            testing::ErrorMatcher,
        },
        kits::images::depth::driver::testing::{
            toy_video_depth_model,
            toy_video_depth_model_card,
        },
        support::testing::cpu_device,
    };

    use super::*;
    use crate::video::{
        LiveBlockStamp,
        VideoDepthMode,
        testing::LiveManualClock,
    };

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    /// A frame of 31x20, its red level `id`'s low byte, its green the high.
    fn frame(id: usize) -> RgbImage {
        RgbImage::from_pixel(31, 20, image::Rgb([id as u8, (id >> 8) as u8, 0]))
    }

    /// A frame's id.
    fn id(frame: &RgbImage) -> usize {
        let [low, high, _] = frame.get_pixel(0, 0).0;
        low as usize + ((high as usize) << 8)
    }

    /// Blocks of `sizes` frames, ids from 0 up, each frame `1 ms` after the
    /// last, from `start`.
    fn blocks(
        sizes: &[usize],
        start: Instant,
    ) -> Vec<LiveCaptureBlock<RgbImage>> {
        let mut next = 0;
        sizes
            .iter()
            .enumerate()
            .map(|(index, &frames)| {
                let stamp = LiveBlockStamp {
                    index,
                    start: start + ms(next as u64),
                    frames,
                    interval: ms(1),
                    window_time: ms(1),
                    delay: ms(2),
                };
                let block = LiveCaptureBlock {
                    stamp,
                    frames: (0..frames)
                        .map(|position| LiveStampedFrame {
                            stamp: LiveFrameStamp {
                                block: stamp,
                                position,
                                offset: ms(position as u64),
                            },
                            frame: frame(next + position),
                        })
                        .collect(),
                };
                next += frames;
                block
            })
            .collect()
    }

    /// The requests waiting.
    fn requests<T>(handoff: &LiveBlockHandoff<T>) -> Vec<Option<Duration>> {
        std::iter::from_fn(|| handoff.try_request())
            .map(|r| r.measured)
            .collect()
    }

    /// A scripted driver-like consumer: 32 frames for its first window, 1 ms
    /// of eval transform each, then 500 ms of model; then 22 a window. Each
    /// request comes only when the block in hand is spent, timing the block
    /// from its first frame taken: 32 + 500 ms, then 22 + 500 ms; the stamps
    /// wait in order.
    #[test]
    fn test_timing_under_a_scripted_driver() {
        let clock = LiveManualClock::default();
        let start = clock.now();
        let (mut frames, mut handoff) = LiveBlockFrames::new(Arc::new(clock.clone()));
        let handed = frames.handed();
        for block in blocks(&[32, 22, 22], start) {
            assert!(handoff.send(Ok(block)));
        }
        let mut taken = vec![];
        for (count, want) in [
            (32, None),
            (22, Some(ms(32 + 500))),
            (22, Some(ms(22 + 500))),
        ] {
            for _ in 0..count {
                taken.push(id(&frames.next().unwrap().unwrap()));
                clock.advance(ms(1));
            }
            assert_eq!(requests(&handoff), [want], "{count} {want:?}");
            clock.advance(ms(500));
        }
        assert_eq!(taken, (0..76).collect::<Vec<_>>());
        assert_eq!((handed.len(), handed.total()), (76, 76));
        assert_eq!(handoff.frames_sent(), 76);
        let stamps: Vec<(usize, usize)> = std::iter::from_fn(|| handed.pop())
            .map(|h| (h.stamp.block.index, h.stamp.position))
            .collect();
        let want: Vec<(usize, usize)> = (0..32)
            .map(|p| (0, p))
            .chain((0..22).map(|p| (1, p)))
            .chain((0..22).map(|p| (2, p)))
            .collect();
        assert_eq!(stamps, want);
        // The sampler is gone: the next ask finds the end.
        drop(handoff);
        assert!(frames.next().is_none());
        assert!(frames.next().is_none());
    }

    /// A sampler on its own thread, blocks sent at requests: the time the
    /// processor waits for a block is not its own (each block is 100 ms
    /// late, the clock moving meanwhile); kept frames come with their
    /// stamps; an error block is an item, the last; after the end nothing
    /// is sent; with the frames dropped, no request comes.
    #[test]
    fn test_waits_kept_frames_and_errors() {
        let clock = LiveManualClock::default();
        let start = clock.now();
        let (mut frames, handoff) = LiveBlockFrames::new(Arc::new(clock.clone()));
        frames.keep_frames();
        let handed = frames.handed();
        let sampler = {
            let clock = clock.clone();
            let mut handoff = handoff;
            std::thread::spawn(move || {
                let mut asked = vec![];
                for block in blocks(&[1, 1], start) {
                    asked.push(handoff.wait_request().unwrap().measured);
                    clock.advance(ms(100));
                    assert!(handoff.send(Ok(block)));
                }
                asked.push(handoff.wait_request().unwrap().measured);
                assert!(handoff.send(Err(BunsenError::sys("the camera is gone"))));
                handoff.end();
                assert!(!handoff.send(Ok(blocks(&[1], start).remove(0))));
                (asked, handoff)
            })
        };
        assert_eq!(id(&frames.next().unwrap().unwrap()), 0);
        clock.advance(ms(40));
        assert_eq!(id(&frames.next().unwrap().unwrap()), 1);
        clock.advance(ms(30));
        ErrorMatcher::sys()
            .message_contains("the camera is gone")
            .assert_err(&frames.next().unwrap());
        assert!(frames.next().is_none());
        let (asked, handoff) = sampler.join().unwrap();
        assert_eq!(asked, [None, Some(ms(40)), Some(ms(30))]);
        let kept: Vec<(usize, usize)> = std::iter::from_fn(|| handed.pop())
            .map(|h| (h.stamp.block.index, id(&h.frame.unwrap())))
            .collect();
        assert_eq!(kept, [(0, 0), (1, 1)]);
        assert_eq!((handed.total(), handoff.frames_sent()), (2, 2));
        drop(frames);
        assert_eq!(handoff.wait_request(), None);
    }

    /// The real drivers over the frames, through the toy Video Depth
    /// Anything model on the CPU, the clock moved 1 s as each window (or
    /// frame) runs.
    ///
    /// - Windowed (blocks of 32, 22, 22): the driver takes the first block
    ///   whole before its first map, and each next block whole before the next
    ///   window's first map: 32 frames and one request, then 54 and two, then
    ///   76 and three; asking past the last block ends the frames and it runs
    ///   its last window on its fill. Each request times its block at 1 s.
    /// - Streaming (blocks of 1): a request a frame, each frame's map before
    ///   the next request; each timed at 1 s.
    ///
    /// Each map pairs with the oldest stamp unclaimed: the frames' order,
    /// every frame its map.
    #[test]
    fn test_real_drivers_pull_by_blocks() {
        let device = cpu_device();
        let (model, card) = (toy_video_depth_model(), toy_video_depth_model_card());
        for mode in [VideoDepthMode::Windowed, VideoDepthMode::Streaming] {
            let shape = mode.try_live_block_shape(32).unwrap();
            let sizes: Vec<usize> = match mode {
                VideoDepthMode::Windowed => vec![32, 22, 22],
                VideoDepthMode::Streaming => vec![1; 5],
            };
            assert_eq!(sizes[0], shape.block_frames(0));
            assert_eq!(sizes[1], shape.block_frames(1));
            let total: usize = sizes.iter().sum();
            let clock = LiveManualClock::default();
            let start = clock.now();
            let (mut frames, mut handoff) = LiveBlockFrames::new(Arc::new(clock.clone()));
            frames.keep_frames();
            let handed = frames.handed();
            for block in blocks(&sizes, start) {
                handoff.send(Ok(block));
            }
            handoff.end();
            let maps = mode
                .try_estimate(&model, &card, frames, &device, 4)
                .unwrap();
            let mut seen = vec![];
            let mut asked = vec![];
            for (m, map) in maps.enumerate() {
                let map = map.unwrap();
                assert_eq!(map.size(), [20, 31]);
                // The run of the window this map is the first of: the clock
                // moves while the processor has the block.
                let first_of_window = match mode {
                    VideoDepthMode::Windowed => m == 0 || (m >= 24 && (m - 24) % 22 == 0),
                    VideoDepthMode::Streaming => true,
                };
                if first_of_window {
                    clock.advance(ms(1000));
                }
                asked.extend(requests(&handoff));
                let window = match mode {
                    VideoDepthMode::Windowed if m < 24 => 0,
                    VideoDepthMode::Windowed => 1 + (m - 24) / 22,
                    VideoDepthMode::Streaming => m,
                };
                let blocks_in = (window + 1).min(sizes.len());
                let taken: usize = sizes[..blocks_in].iter().sum();
                let what = format!("{mode:?} map {m}");
                assert_eq!(m + handed.len(), taken, "{what}");
                let want_asks = if blocks_in == window + 1 {
                    blocks_in
                } else {
                    // Past the last block: the ask that found the end.
                    blocks_in + 1
                };
                assert_eq!(asked.len(), want_asks, "{what}");
                let pair = handed.pop().unwrap();
                assert_eq!(id(pair.frame.as_ref().unwrap()), m, "{what}");
                seen.push((pair.stamp.block.index, pair.stamp.position));
            }
            asked.extend(requests(&handoff));
            assert_eq!(seen.len(), total, "{mode:?}");
            assert!(handed.is_empty());
            let want: Vec<Option<Duration>> = std::iter::once(None)
                .chain(sizes.iter().map(|_| Some(ms(1000))))
                .collect();
            assert_eq!(asked, want, "{mode:?}");
            let stamps: Vec<(usize, usize)> = sizes
                .iter()
                .enumerate()
                .flat_map(|(b, &n)| (0..n).map(move |p| (b, p)))
                .collect();
            assert_eq!(seen, stamps, "{mode:?}");
        }
    }
}
