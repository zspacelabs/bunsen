//! A live source's newest frame, and the source a driver reads it from.

use std::{
    cell::RefCell,
    collections::VecDeque,
    fmt,
    rc::Rc,
    sync::{
        Arc,
        Condvar,
        Mutex,
        MutexGuard,
        PoisonError,
    },
    thread::JoinHandle,
};

use bunsen::{
    errors::{
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
    },
    kits::images::support::frames::ImageFrameSource,
};
use image::RgbImage;
use serde::Serialize;

/// The counts of a [`NewestFrameSlot`]'s items: each posted item is taken,
/// dropped (a newer one took its place, or the slot closed on it), or
/// waiting in the slot (at most one).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct LiveFrameCounts {
    /// The items posted.
    pub posted: usize,

    /// The items taken.
    pub taken: usize,

    /// The items dropped unseen: replaced by a newer one, or in the slot when
    /// it closed.
    pub dropped: usize,
}

impl LiveFrameCounts {
    /// The items neither taken nor dropped: the one waiting, or none.
    pub fn waiting(&self) -> usize {
        self.posted - self.taken - self.dropped
    }
}

/// The state behind a [`NewestFrameSlot`]'s lock.
#[derive(Debug)]
struct SlotState<T> {
    item: Option<T>,
    counts: LiveFrameCounts,
    /// The producer posts no more: a take gets the item left, then `None`.
    ended: bool,
    /// The consumer takes no more: posts are refused, takes get `None`.
    closed: bool,
}

/// A mailbox of one slot between a producer and a consumer: the newest item
/// wins. A post replaces an item not yet taken, which is counted dropped; a
/// take waits for an item, and takes it.
///
/// It is how a live source's frames reach a model slower than the source:
/// the reader thread posts every frame, the model takes the newest when it is
/// ready, and the frames in between are dropped.
///
/// - [`end`](Self::end): the producer has no more; a take gets the item left,
///   then `None`.
/// - [`close`](Self::close): the consumer stops; the item left is dropped,
///   every take returns `None` at once, and a post is refused, so the producer
///   stops.
#[derive(Debug)]
pub struct NewestFrameSlot<T> {
    state: Mutex<SlotState<T>>,
    changed: Condvar,
}

impl<T> Default for NewestFrameSlot<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> NewestFrameSlot<T> {
    /// An empty slot, open.
    pub fn new() -> Self {
        Self {
            state: Mutex::new(SlotState {
                item: None,
                counts: LiveFrameCounts::default(),
                ended: false,
                closed: false,
            }),
            changed: Condvar::new(),
        }
    }

    /// The state, through a poisoned lock too: its updates are whole, so a
    /// panic elsewhere leaves it consistent.
    fn lock(&self) -> MutexGuard<'_, SlotState<T>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Posts `item`, dropping the one waiting, if any.
    ///
    /// # Returns
    /// `false` once the slot is closed: `item` is dropped, uncounted, and the
    /// producer should stop.
    pub fn post(
        &self,
        item: T,
    ) -> bool {
        let mut state = self.lock();
        if state.closed {
            return false;
        }
        state.counts.posted += 1;
        if state.item.replace(item).is_some() {
            state.counts.dropped += 1;
        }
        self.changed.notify_all();
        true
    }

    /// Takes the item waiting, waiting for one when there is none.
    ///
    /// # Returns
    /// `None` once the slot is closed, or once it has ended and its last item
    /// is taken.
    pub fn take(&self) -> Option<T> {
        let mut state = self.lock();
        loop {
            if state.closed {
                return None;
            }
            if let Some(item) = state.item.take() {
                state.counts.taken += 1;
                return Some(item);
            }
            if state.ended {
                return None;
            }
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Takes the item waiting, if one is; never waits.
    ///
    /// # Returns
    /// `None` when none waits, or once the slot is closed.
    pub fn try_take(&self) -> Option<T> {
        let mut state = self.lock();
        if state.closed {
            return None;
        }
        let item = state.item.take()?;
        state.counts.taken += 1;
        Some(item)
    }

    /// The producer has no more items: a take gets the item waiting, then
    /// `None`.
    pub fn end(&self) {
        self.lock().ended = true;
        self.changed.notify_all();
    }

    /// The consumer stops: the item waiting is dropped (counted), every take
    /// returns `None`, and every post is refused. Closing again does nothing.
    pub fn close(&self) {
        let mut state = self.lock();
        if !state.closed {
            state.closed = true;
            if state.item.take().is_some() {
                state.counts.dropped += 1;
            }
        }
        self.changed.notify_all();
    }

    /// Whether the slot is closed.
    pub fn is_closed(&self) -> bool {
        self.lock().closed
    }

    /// The counts so far.
    pub fn counts(&self) -> LiveFrameCounts {
        self.lock().counts
    }
}

/// A live frame source's items, as a reader thread posts them.
pub type LiveFrameSlot = NewestFrameSlot<BunsenResult<RgbImage>>;

/// A thread that reads a frame source as fast as it yields, posting each
/// frame to a [`LiveFrameSlot`], so a slower consumer takes the newest
/// frame and the frames it had no time for are dropped.
///
/// The thread posts the source's frames until it ends, yields an error (the
/// error is posted, the last item), or the slot closes; then it drops the
/// source (an `ffmpeg` camera's child killed and reaped) and ends the slot.
///
/// [`stop`](Self::stop), or dropping the reader, closes the slot and joins
/// the thread, which notices the close at its next frame: a live camera's
/// next capture.
pub struct LiveFrameReader {
    slot: Arc<LiveFrameSlot>,
    frame_rate: Option<f64>,
    thread: Option<JoinHandle<()>>,
}

impl fmt::Debug for LiveFrameReader {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        f.debug_struct("LiveFrameReader")
            .field("counts", &self.slot.counts())
            .field("frame_rate", &self.frame_rate)
            .field("running", &self.thread.is_some())
            .finish()
    }
}

impl LiveFrameReader {
    /// The thread's name.
    pub const THREAD_NAME: &'static str = "bunsen-live-frames";

    /// Starts the thread reading `source`.
    ///
    /// # Errors
    /// A [`Sys`](bunsen::errors::BunsenErrorCategory::Sys) failure to start
    /// the thread.
    pub fn try_spawn<S: ImageFrameSource + Send + 'static>(source: S) -> BunsenResult<Self> {
        let slot = Arc::new(LiveFrameSlot::new());
        let frame_rate = source.frame_rate();
        let thread = {
            let slot = slot.clone();
            std::thread::Builder::new()
                .name(Self::THREAD_NAME.to_string())
                .spawn(move || Self::read(source, &slot))
                .or_category(BunsenErrorCategory::Sys, "starting the frame reader thread")?
        };
        Ok(Self {
            slot,
            frame_rate,
            thread: Some(thread),
        })
    }

    /// The thread's loop: `source` posted to `slot`, as [`LiveFrameReader`]
    /// says.
    fn read<S: ImageFrameSource>(
        mut source: S,
        slot: &LiveFrameSlot,
    ) {
        for frame in source.by_ref() {
            let failed = frame.is_err();
            if !slot.post(frame) || failed {
                break;
            }
        }
        drop(source);
        slot.end();
    }

    /// The slot the thread posts to.
    pub fn slot(&self) -> &Arc<LiveFrameSlot> {
        &self.slot
    }

    /// The source's frame rate, when it knows one.
    pub fn frame_rate(&self) -> Option<f64> {
        self.frame_rate
    }

    /// Closes the slot and joins the thread.
    ///
    /// # Returns
    /// The slot's final counts: every frame read was taken or dropped.
    pub fn stop(mut self) -> LiveFrameCounts {
        self.join();
        self.slot.counts()
    }

    /// Closes the slot and joins the thread, once.
    fn join(&mut self) {
        self.slot.close();
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            log::warn!("{}: the frame reader thread panicked", Self::THREAD_NAME);
        }
    }
}

impl Drop for LiveFrameReader {
    /// Closes the slot and joins the thread, unless [`stop`](Self::stop) has.
    fn drop(&mut self) {
        self.join();
    }
}

/// The frames a [`LiveFrames`] handed out and no one has claimed: for
/// pairing each depth map with the frame it is of, the driver yielding maps
/// in its frames' order.
#[derive(Clone, Debug, Default)]
pub struct LiveKeptFrames {
    frames: Rc<RefCell<VecDeque<RgbImage>>>,
}

impl LiveKeptFrames {
    /// Keeps `frame`, the newest.
    fn push(
        &self,
        frame: RgbImage,
    ) {
        self.frames.borrow_mut().push_back(frame);
    }

    /// The oldest frame kept, no longer kept.
    pub fn pop(&self) -> Option<RgbImage> {
        self.frames.borrow_mut().pop_front()
    }

    /// The count of frames kept.
    pub fn len(&self) -> usize {
        self.frames.borrow().len()
    }

    /// Whether no frame is kept.
    pub fn is_empty(&self) -> bool {
        self.frames.borrow().is_empty()
    }
}

/// A live source's frames, as a video depth driver reads them: an
/// [`ImageFrameSource`] over a [`LiveFrameSlot`], each frame the newest when
/// the driver asks, waiting for one when none is new. The driver sees the
/// source's frames with gaps where frames were dropped while it was busy.
///
/// It ends when the slot ends (the source's end) or closes (a stop), and
/// knows no count of frames left. With [`keep_frames`](Self::keep_frames),
/// each frame handed out is also kept, in order, for its depth map.
#[derive(Debug)]
pub struct LiveFrames {
    slot: Arc<LiveFrameSlot>,
    frame_rate: Option<f64>,
    kept: Option<LiveKeptFrames>,
}

impl LiveFrames {
    /// The frames of `slot`, of a source of `frame_rate`.
    pub fn new(
        slot: Arc<LiveFrameSlot>,
        frame_rate: Option<f64>,
    ) -> Self {
        Self {
            slot,
            frame_rate,
            kept: None,
        }
    }

    /// Keeps each frame handed out, in order, in the frames returned.
    pub fn keep_frames(&mut self) -> LiveKeptFrames {
        self.kept.get_or_insert_default().clone()
    }
}

impl Iterator for LiveFrames {
    type Item = BunsenResult<RgbImage>;

    fn next(&mut self) -> Option<Self::Item> {
        let frame = self.slot.take()?;
        if let (Some(kept), Ok(frame)) = (&self.kept, &frame) {
            kept.push(frame.clone());
        }
        Some(frame)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, None)
    }
}

impl ImageFrameSource for LiveFrames {
    fn frame_rate(&self) -> Option<f64> {
        self.frame_rate
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::atomic::{
            AtomicUsize,
            Ordering,
        },
        thread,
        time::Duration,
    };

    use bunsen::errors::{
        BunsenError,
        testing::ErrorMatcher,
    };

    use super::*;

    /// A frame of 1x1, its red level `level`.
    fn frame(level: u8) -> RgbImage {
        RgbImage::from_pixel(1, 1, image::Rgb([level, 0, 0]))
    }

    /// A frame's red level.
    fn level(frame: &RgbImage) -> u8 {
        frame.get_pixel(0, 0).0[0]
    }

    /// The newest post wins: each post over one not taken drops it; a take
    /// takes the one waiting; the counts add up.
    #[test]
    fn test_newest_wins() {
        let slot = NewestFrameSlot::new();
        assert!(slot.post(1));
        assert!(slot.post(2));
        assert!(slot.post(3));
        assert_eq!(slot.take(), Some(3));
        assert!(slot.post(4));
        assert_eq!(slot.take(), Some(4));
        assert!(slot.post(5));
        let counts = slot.counts();
        assert_eq!(
            counts,
            LiveFrameCounts {
                posted: 5,
                taken: 2,
                dropped: 2,
            }
        );
        assert_eq!(counts.waiting(), 1);
    }

    /// A try-take takes the item waiting, counted, and never waits: `None`
    /// on an empty slot, and once the slot is closed.
    #[test]
    fn test_try_take() {
        let slot = NewestFrameSlot::new();
        assert_eq!(slot.try_take(), None);
        slot.post(1);
        slot.post(2);
        assert_eq!(slot.try_take(), Some(2));
        assert_eq!(slot.try_take(), None);
        slot.post(3);
        slot.close();
        assert_eq!(slot.try_take(), None);
        assert_eq!(
            slot.counts(),
            LiveFrameCounts {
                posted: 3,
                taken: 1,
                dropped: 2,
            }
        );
    }

    /// After the end, a take gets the item left, then `None`; posts still
    /// count until the close.
    #[test]
    fn test_end_delivers_the_last_item() {
        let slot = NewestFrameSlot::new();
        slot.post(1);
        slot.post(2);
        slot.end();
        assert_eq!(slot.take(), Some(2));
        assert_eq!(slot.take(), None);
        assert_eq!(slot.counts().waiting(), 0);
        assert_eq!(slot.counts().dropped, 1);
    }

    /// The close drops the item left, counted; takes are `None`, posts
    /// refused and uncounted; closing twice is once.
    #[test]
    fn test_close_drops_and_refuses() {
        let slot = NewestFrameSlot::new();
        slot.post(1);
        slot.close();
        slot.close();
        assert!(slot.is_closed());
        assert_eq!(slot.take(), None);
        assert!(!slot.post(2));
        assert_eq!(
            slot.counts(),
            LiveFrameCounts {
                posted: 1,
                taken: 0,
                dropped: 1,
            }
        );
    }

    /// A take waiting on an empty slot wakes for a post, for the end, and for
    /// the close.
    #[test]
    fn test_a_waiting_take_wakes() {
        for wake in ["post", "end", "close"] {
            let slot = Arc::new(NewestFrameSlot::new());
            let taker = {
                let slot = slot.clone();
                thread::spawn(move || slot.take())
            };
            thread::sleep(Duration::from_millis(20));
            match wake {
                "post" => assert!(slot.post(7)),
                "end" => slot.end(),
                _ => slot.close(),
            }
            let taken = taker.join().unwrap();
            assert_eq!(taken, (wake == "post").then_some(7), "{wake}");
        }
    }

    /// A source of `count` frames, levels 0 up, that counts the frames it
    /// yields and waits `pause` before each; endless without a `count`.
    struct PacedFrames {
        count: Option<usize>,
        pause: Duration,
        yielded: Arc<AtomicUsize>,
    }

    impl Iterator for PacedFrames {
        type Item = BunsenResult<RgbImage>;

        fn next(&mut self) -> Option<Self::Item> {
            let index = self.yielded.load(Ordering::SeqCst);
            if self.count.is_some_and(|count| index >= count) {
                return None;
            }
            thread::sleep(self.pause);
            self.yielded.fetch_add(1, Ordering::SeqCst);
            Some(Ok(frame(index as u8)))
        }
    }

    impl ImageFrameSource for PacedFrames {
        fn frame_rate(&self) -> Option<f64> {
            Some(1.0 / self.pause.as_secs_f64())
        }
    }

    /// A reader of a finite source posts every frame, then ends the slot: the
    /// frames taken are in order, each newer than the last, and every frame
    /// read is taken or dropped.
    #[test]
    fn test_reader_of_a_finite_source() {
        let yielded = Arc::new(AtomicUsize::new(0));
        let reader = LiveFrameReader::try_spawn(PacedFrames {
            count: Some(40),
            pause: Duration::from_millis(1),
            yielded: yielded.clone(),
        })
        .unwrap();
        assert_eq!(reader.frame_rate(), Some(1000.0));
        let mut frames = LiveFrames::new(reader.slot().clone(), reader.frame_rate());
        assert_eq!(frames.frames_left(), None);
        let mut taken = vec![];
        for frame in frames.by_ref() {
            taken.push(level(&frame.unwrap()));
            thread::sleep(Duration::from_millis(3));
        }
        assert!(taken.windows(2).all(|w| w[0] < w[1]), "{taken:?}");
        assert_eq!(taken.last(), Some(&39));
        let counts = reader.stop();
        assert_eq!(counts.posted, 40);
        assert_eq!(counts.taken, taken.len());
        assert_eq!(counts.taken + counts.dropped, 40);
        assert!(counts.dropped > 0, "{counts:?}");
    }

    /// Stopping a reader of an endless source closes the slot, joins the
    /// thread, and the counts add up.
    #[test]
    fn test_reader_stop_of_an_endless_source() {
        let yielded = Arc::new(AtomicUsize::new(0));
        let reader = LiveFrameReader::try_spawn(PacedFrames {
            count: None,
            pause: Duration::from_millis(1),
            yielded: yielded.clone(),
        })
        .unwrap();
        let mut frames = LiveFrames::new(reader.slot().clone(), None);
        for _ in 0..3 {
            frames.next().unwrap().unwrap();
        }
        let counts = reader.stop();
        assert_eq!(frames.next().map(|f| f.is_ok()), None);
        assert_eq!(counts.taken, 3);
        assert_eq!(counts.waiting(), 0);
        // The frame read as the slot closed is refused, not posted.
        let read = yielded.load(Ordering::SeqCst);
        assert!(
            read == counts.posted || read == counts.posted + 1,
            "{read} {counts:?}"
        );
    }

    /// A source's error is posted, the last item: the reader reads no more.
    #[test]
    fn test_reader_ends_at_an_error() {
        let source = vec![
            Ok(frame(0)),
            Err(BunsenError::sys("the camera is gone")),
            Ok(frame(2)),
        ];
        struct Script(std::vec::IntoIter<BunsenResult<RgbImage>>);
        impl Iterator for Script {
            type Item = BunsenResult<RgbImage>;

            fn next(&mut self) -> Option<Self::Item> {
                self.0.next()
            }
        }
        impl ImageFrameSource for Script {}
        let reader = LiveFrameReader::try_spawn(Script(source.into_iter())).unwrap();
        let frames = LiveFrames::new(reader.slot().clone(), None);
        let last = frames.last().unwrap();
        ErrorMatcher::sys()
            .message_contains("the camera is gone")
            .assert_err(&last);
        assert_eq!(reader.stop().posted, 2);
    }

    /// Kept frames are the frames handed out, in order, until popped.
    #[test]
    fn test_kept_frames() {
        let slot = Arc::new(LiveFrameSlot::new());
        let mut frames = LiveFrames::new(slot.clone(), None);
        let kept = frames.keep_frames();
        assert!(kept.is_empty());
        for level in [3, 5] {
            slot.post(Ok(frame(level)));
            frames.next().unwrap().unwrap();
        }
        slot.post(Err(BunsenError::sys("a bad frame")));
        assert!(frames.next().unwrap().is_err());
        assert_eq!(kept.len(), 2);
        assert_eq!(kept.pop().map(|f| level(&f)), Some(3));
        assert_eq!(kept.pop().map(|f| level(&f)), Some(5));
        assert_eq!(kept.pop(), None);
    }
}
