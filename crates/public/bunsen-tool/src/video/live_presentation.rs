//! [`LivePresentationClock`]: when a live run shows each depth map.

use std::time::{
    Duration,
    Instant,
};

use crate::video::LiveFrameStamp;

/// When a depth map is shown, as [`LivePresentationClock::schedule`] gives
/// it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveShowTime {
    /// When to show it.
    pub at: Instant,

    /// Its latency: from its frame's capture to `at`.
    pub latency: Duration,

    /// Whether it came late: it is shown at once, and the delay grew.
    pub late: bool,
}

/// When a live run shows each depth map: at its block's display start plus
/// its frame's offset in the block, the display start its block's capture
/// start plus one delay L, so every frame is shown L after its capture, and
/// the maps keep the frames' spacing.
///
/// - **The delay:** each capture block carries the L that shows it on time
///   ([`LiveBlockStamp::delay`](crate::video::LiveBlockStamp::delay), 2D plus
///   the windowed driver's blend shift of 8·D/W at the interval D/W). A block's
///   delay is set at its first map and held for the block: when its target is
///   higher, L rises to it (the display holds its last map the difference
///   longer, once); when lower, L falls to it, by at most [`FALL`](Self::FALL)
///   of the capture gap before the block's first frame a block, so no two maps
///   are shown closer than half their frames' gap.
/// - **A late map** (its time past when it arrives) is shown at once, and L
///   grows by its lateness, for the rest of its block too: the frames after it
///   keep their spacing.
/// - **Reblocking:** the windowed driver's output is not its input's blocks: it
///   yields a block's last 8 maps with the next block's first 14. The maps come
///   in frame order, each with its own stamp, and each is shown at its own
///   block's start plus its offset; under one delay the output's blocks keep
///   the frames' spacing, whatever their bounds.
///
/// The display shows each map at its time, in order: the times never go
/// back.
#[derive(Clone, Debug, Default)]
pub struct LivePresentationClock {
    delay: Option<Duration>,
    block: Option<usize>,
    last: Option<(Instant, Instant)>,
    late: usize,
}

impl LivePresentationClock {
    /// The most L falls at a block's start, as a share of the capture gap
    /// between the block's first frame and the frame before it.
    pub const FALL: f64 = 0.5;

    /// A clock with no map scheduled.
    pub fn new() -> Self {
        Self::default()
    }

    /// The delay L now; none before a map.
    pub fn delay(&self) -> Option<Duration> {
        self.delay
    }

    /// The maps that came late.
    pub fn late(&self) -> usize {
        self.late
    }

    /// The time to show the map of the frame `stamp`, the map in hand at
    /// `arrived`. The maps are scheduled in their frames' order.
    pub fn schedule(
        &mut self,
        stamp: &LiveFrameStamp,
        arrived: Instant,
    ) -> LiveShowTime {
        let captured = stamp.captured_at();
        if self.block != Some(stamp.block.index) {
            self.block = Some(stamp.block.index);
            let target = stamp.block.delay;
            let delay = match (self.delay, self.last) {
                (Some(delay), Some((last_captured, _))) if target < delay => {
                    let gap = captured.saturating_duration_since(last_captured);
                    target.max(delay.saturating_sub(gap.mul_f64(Self::FALL)))
                }
                _ => target,
            };
            self.delay = Some(delay);
        }
        let mut delay = self.delay.unwrap_or(stamp.block.delay);
        let mut at = captured + delay;
        let late = at < arrived;
        if late {
            delay += arrived - at;
            self.delay = Some(delay);
            self.late += 1;
            at = arrived;
        }
        if let Some((_, last_at)) = self.last {
            at = at.max(last_at);
        }
        self.last = Some((captured, at));
        LiveShowTime {
            at,
            latency: at - captured,
            late,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video::LiveBlockStamp;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    /// The stamp of frame `position` of a block of `frames` frames, 100 ms
    /// apart, from `start`, its delay `delay`.
    fn stamp(
        index: usize,
        start: Instant,
        position: usize,
        delay: Duration,
    ) -> LiveFrameStamp {
        LiveFrameStamp {
            block: LiveBlockStamp {
                index,
                start,
                frames: 4,
                interval: ms(100),
                window_time: ms(400),
                delay,
            },
            position,
            offset: ms(100) * position as u32,
        }
    }

    /// On time, each map is shown its block's delay after its capture: its
    /// block's display start plus its offset.
    #[test]
    fn test_on_time() {
        let t0 = Instant::now();
        let mut clock = LivePresentationClock::new();
        assert_eq!(clock.delay(), None);
        for p in 0..4 {
            let shown = clock.schedule(&stamp(0, t0, p, ms(900)), t0 + ms(800));
            assert_eq!(shown.at, t0 + ms(900) + ms(100) * p as u32);
            assert_eq!(shown.latency, ms(900));
            assert!(!shown.late);
        }
        assert_eq!((clock.delay(), clock.late()), (Some(ms(900)), 0));
    }

    /// A late map is shown at once and L grows by its lateness: the rest of
    /// its block keeps its spacing at the new L, and so do later blocks of
    /// the same target, until L falls back.
    #[test]
    fn test_late_map() {
        let t0 = Instant::now();
        let mut clock = LivePresentationClock::new();
        clock.schedule(&stamp(0, t0, 0, ms(900)), t0 + ms(800));
        // Frame 1 (captured at 100 ms, due at 1000 ms) comes at 1250 ms.
        let shown = clock.schedule(&stamp(0, t0, 1, ms(900)), t0 + ms(1250));
        assert!(shown.late);
        assert_eq!(shown.at, t0 + ms(1250));
        assert_eq!(clock.delay(), Some(ms(1150)));
        for p in 2..4 {
            let shown = clock.schedule(&stamp(0, t0, p, ms(900)), t0 + ms(1250));
            assert_eq!(shown.latency, ms(1150));
            assert!(!shown.late);
        }
        assert_eq!(clock.late(), 1);
    }

    /// L falls to a lower target by at most half the capture gap a block:
    /// the gap between blocks' maps shrinks to half, never to nothing; then
    /// it holds at the target. A higher target is taken at once.
    #[test]
    fn test_fall_and_rise() {
        let t0 = Instant::now();
        // From 1200 ms to a target of 900: 50 ms a block, then held.
        let mut clock = LivePresentationClock::new();
        let mut delays = vec![];
        let mut gaps = vec![];
        let mut last_at: Option<Instant> = None;
        for k in 0..9 {
            let start = t0 + ms(400) * k as u32;
            let target = if k == 0 { ms(1200) } else { ms(900) };
            for p in 0..4 {
                let shown = clock.schedule(&stamp(k, start, p, target), start);
                assert!(!shown.late);
                if let Some(last_at) = last_at {
                    gaps.push((shown.at - last_at).as_millis());
                }
                last_at = Some(shown.at);
            }
            delays.push(clock.delay().unwrap().as_millis());
        }
        // Within a block the frames' 100 ms; at a falling block's start, 50.
        let boundaries: Vec<u128> = gaps.iter().skip(3).step_by(4).copied().collect();
        assert_eq!(boundaries, [50, 50, 50, 50, 50, 50, 100, 100]);
        assert!(
            gaps.iter()
                .enumerate()
                .all(|(i, &g)| i % 4 == 3 || g == 100)
        );
        assert_eq!(delays, [1200, 1150, 1100, 1050, 1000, 950, 900, 900, 900]);
        // A higher target is taken at once.
        let start = t0 + ms(400) * 9;
        clock.schedule(&stamp(9, start, 0, ms(1300)), start);
        assert_eq!(clock.delay(), Some(ms(1300)));
    }
}
