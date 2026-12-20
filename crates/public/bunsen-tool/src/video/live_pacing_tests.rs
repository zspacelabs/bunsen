//! The live pacing parts together: the sampler, the processor's time, the
//! driver's output order and the presentation clock, simulated on one clock.

use std::{
    collections::VecDeque,
    time::{
        Duration,
        Instant,
    },
};

use bunsen::kits::images::depth::driver::video::VideoDepthConfig;

use super::*;

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

fn windowed() -> LiveBlockShape {
    LiveBlockShape::try_windowed(32, &VideoDepthConfig::new()).unwrap()
}

/// The pipeline the sampler thread and the processor run, simulated on one
/// clock: the sampler samples at each step's time (frame ids from 0), and at
/// a full block hands it over at once when the processor is waiting, or,
/// while it is busy, pauses until it is done, then resamples the block's
/// last frame at that time and hands it over. The processor takes each block
/// `times[k]` (the last time for the rest), then yields the maps of every
/// frame it has but the driver's lag (`shift`: the windowed driver's last
/// 8), in order, each with its stamp, as the driver does.
struct Simulation {
    sampler: LivePacedSampler<usize>,
    now: Instant,
    busy_until: Option<Instant>,
    measured: Option<Duration>,
    handed_at: Vec<Instant>,
    next_id: usize,
    waiting: VecDeque<(usize, LiveFrameStamp)>,
    maps: Vec<SimulatedMap>,
}

/// A map out of the simulated driver: its frame, its stamp, when it came.
#[derive(Clone, Copy, Debug)]
struct SimulatedMap {
    id: usize,
    stamp: LiveFrameStamp,
    arrived: Instant,
}

impl Simulation {
    fn new(
        shape: LiveBlockShape,
        max_rate: Option<f64>,
        d0: Duration,
    ) -> Self {
        let now = Instant::now();
        Self {
            sampler: LivePacedSampler::new(shape, max_rate, LiveWindowTimeEstimate::new(d0), now),
            now,
            busy_until: None,
            measured: None,
            handed_at: vec![],
            next_id: 0,
            waiting: VecDeque::new(),
            maps: vec![],
        }
    }

    /// Runs until `blocks` blocks are handed over.
    fn run(
        &mut self,
        blocks: usize,
        times: &[Duration],
    ) -> Vec<LiveCaptureBlock<usize>> {
        let mut out = vec![];
        while out.len() < blocks {
            match self.sampler.next_step() {
                LiveSamplerStep::SampleAt(at) => {
                    self.now = self.now.max(at);
                    self.sampler.sample(self.next_id, self.now);
                    self.next_id += 1;
                }
                LiveSamplerStep::HandOver => {
                    if let Some(busy_until) = self.busy_until
                        && busy_until > self.now
                    {
                        self.now = busy_until;
                        self.sampler.sample(self.next_id, self.now);
                        self.next_id += 1;
                    }
                    let block = self.sampler.hand_over(self.measured).unwrap();
                    let k = self.handed_at.len();
                    let time = times[k.min(times.len() - 1)];
                    self.handed_at.push(self.now);
                    self.busy_until = Some(self.now + time);
                    self.measured = Some(time);
                    self.waiting
                        .extend(block.frames.iter().map(|f| (f.frame, f.stamp)));
                    let out_now = self.waiting.len() - self.sampler.shape().shift;
                    for (id, stamp) in self.waiting.drain(..out_now) {
                        self.maps.push(SimulatedMap {
                            id,
                            stamp,
                            arrived: self.now + time,
                        });
                    }
                    out.push(block);
                }
            }
        }
        out
    }
}

/// The capture times of a block's frames, from `origin`.
fn capture_times(
    block: &LiveCaptureBlock<usize>,
    origin: Instant,
) -> Vec<Duration> {
    block
        .frames
        .iter()
        .map(|f| f.stamp.captured_at() - origin)
        .collect()
}

/// Steady state, windowed: the first block's 32 frames are D/32 apart,
/// every later block's 22 are D/22 apart, the grid unbroken across
/// blocks; each block spans D; the processor, D a block, always finds the
/// next block full as it asks; nothing is resampled; each block's stamp
/// carries D, its interval and L = 2D + 8·D/W.
#[test]
fn test_steady_state_spacing() {
    let d = ms(2200);
    let mut sim = Simulation::new(windowed(), None, d);
    let origin = sim.now;
    let blocks = sim.run(5, &[d]);
    let mut expected = Duration::ZERO;
    for (k, block) in blocks.iter().enumerate() {
        let (frames, interval) = if k == 0 {
            (32, ms(68) + Duration::from_micros(750))
        } else {
            (22, ms(100))
        };
        if k > 0 {
            expected += interval;
        }
        let want: Vec<Duration> = (0..frames)
            .map(|i| expected + interval * i as u32)
            .collect();
        assert_eq!(capture_times(block, origin), want, "block {k}");
        expected = *want.last().unwrap();
        let stamp = block.stamp;
        assert_eq!(
            (stamp.index, stamp.frames, stamp.interval, stamp.window_time),
            (k, frames, interval, d)
        );
        assert_eq!(stamp.delay, 2 * d + 8 * interval);
        assert!(
            block
                .frames
                .iter()
                .enumerate()
                .all(|(i, f)| f.stamp.position == i && f.stamp.block == stamp)
        );
    }
    // Block k is handed over at its last sample; the processor is done
    // with block k - 1 just then: no pause.
    for (k, block) in blocks.iter().enumerate() {
        assert_eq!(
            sim.handed_at[k],
            block.frames.last().unwrap().stamp.captured_at()
        );
    }
    assert_eq!(
        sim.sampler.counts(),
        LiveSamplerCounts {
            sampled: 32 + 4 * 22,
            resampled: 0,
            blocks: 5,
        }
    );
    assert_eq!(sim.sampler.window_time().estimate(), d);
}

/// Streaming: a frame a block, D apart; L = 2D.
#[test]
fn test_streaming_spacing() {
    let d = ms(300);
    let mut sim = Simulation::new(LiveBlockShape::streaming(), None, d);
    let origin = sim.now;
    let blocks = sim.run(6, &[d]);
    for (k, block) in blocks.iter().enumerate() {
        assert_eq!(capture_times(block, origin), vec![d * k as u32]);
        assert_eq!(block.stamp.delay, 2 * d);
    }
    assert_eq!(sim.sampler.counts().resampled, 0);
}

/// `--fps` caps the rate: with D/W shorter than `1/fps`, the frames are
/// `1/fps` apart, within and across blocks, and L spans the longer
/// block; the processor waits for each block.
#[test]
fn test_fps_cap() {
    let d = ms(220);
    let mut sim = Simulation::new(windowed(), Some(8.0), d);
    let origin = sim.now;
    let blocks = sim.run(3, &[d]);
    let all: Vec<Duration> = blocks
        .iter()
        .flat_map(|b| capture_times(b, origin))
        .collect();
    assert_eq!(all.len(), 32 + 22 + 22);
    assert!(all.windows(2).all(|w| w[1] - w[0] == ms(125)), "{all:?}");
    for block in &blocks {
        assert_eq!(block.stamp.interval, ms(125));
        assert_eq!(
            block.stamp.delay,
            ms(125) * (block.stamp.frames as u32 + 8) + d
        );
    }
}

/// An overrun: the processor takes 1.5·D over block 2. Block 3 fills
/// while it is busy, and the sampler pauses (no sample for D/2); at the
/// late request block 3's last frame is the newest, its offset D/2 late,
/// the frame it replaced dropped; nothing else is dropped. D rises to
/// 1.25·D, so block 4 samples sparser and starts D/W' after the
/// resampled frame; then D falls back towards D, with no more pauses.
#[test]
fn test_overrun() {
    let d = ms(2200);
    let mut times = vec![d; 40];
    times[2] = d * 3 / 2;
    let mut sim = Simulation::new(windowed(), None, d);
    let origin = sim.now;
    let blocks = sim.run(40, &times);

    let block3 = capture_times(&blocks[3], origin);
    let block2_last = *capture_times(&blocks[2], origin).last().unwrap();
    assert!(block3.windows(2).take(20).all(|w| w[1] - w[0] == ms(100)));
    let normal_last = block2_last + ms(100) * 22;
    assert_eq!(*block3.last().unwrap(), normal_last + d / 2);
    assert_eq!(blocks[3].frames.last().unwrap().frame, 32 + 22 * 3);
    assert_eq!(blocks[4].frames[0].frame, 32 + 22 * 3 + 1);
    assert_eq!(sim.sampler.counts().resampled, 1);
    assert_eq!(
        sim.handed_at[3],
        blocks[3].frames.last().unwrap().stamp.captured_at()
    );

    // Block 4 is paced by D after the overrun: 1.25·D.
    let raised = d * 5 / 4;
    assert_eq!(blocks[4].stamp.window_time, raised);
    assert_eq!(blocks[4].stamp.interval, raised / 22);
    let block4 = capture_times(&blocks[4], origin);
    assert_eq!(block4[0], *block3.last().unwrap() + raised / 22);

    // Then D settles, falling each block, and never overruns again.
    let estimates: Vec<Duration> = blocks[4..].iter().map(|b| b.stamp.window_time).collect();
    assert!(estimates.windows(2).all(|w| w[1] < w[0]), "{estimates:?}");
    assert!(*estimates.last().unwrap() - d < ms(30), "{estimates:?}");
    assert_eq!(sim.sampler.counts().resampled, 1);
}

/// Each map's show time, scheduled as it comes.
fn present(maps: &[SimulatedMap]) -> (Vec<LiveShowTime>, LivePresentationClock) {
    let mut clock = LivePresentationClock::new();
    let shown = maps
        .iter()
        .map(|m| clock.schedule(&m.stamp, m.arrived))
        .collect();
    (shown, clock)
}

/// The presentation in steady state: every frame's latency is its block's
/// L, none late: windowed, 2D + 8·D/22 from the second block on (the first,
/// of 32 frames, 2D + 8·D/32); streaming, 2D. Every frame has its map, in
/// order.
#[test]
fn test_presentation_steady_state() {
    let d = ms(2200);
    let mut sim = Simulation::new(windowed(), None, d);
    sim.run(8, &[d]);
    assert_eq!(sim.maps.len(), 32 + 7 * 22 - 8);
    assert!(sim.maps.iter().enumerate().all(|(i, m)| m.id == i));
    let (shown, clock) = present(&sim.maps);
    assert_eq!(clock.late(), 0);
    for (map, show) in sim.maps.iter().zip(&shown) {
        let want = if map.stamp.block.index == 0 {
            2 * d + 8 * d / 32
        } else {
            2 * d + 8 * d / 22
        };
        assert_eq!(show.latency, want, "{map:?}");
        assert!(!show.late);
        assert!(show.at >= map.arrived);
    }
    assert_eq!(clock.delay(), Some(ms(5200)));

    let d = ms(300);
    let mut sim = Simulation::new(LiveBlockShape::streaming(), None, d);
    sim.run(10, &[d]);
    let (shown, clock) = present(&sim.maps);
    assert_eq!(sim.maps.len(), 10);
    assert!(shown.iter().all(|s| s.latency == 2 * d && !s.late));
    assert_eq!(clock.late(), 0);
}

/// The windowed driver's output blocks are not its input's: each after the
/// first is a block's last 8 maps and the next block's first 14, all in
/// hand at once. Shown at their own blocks' starts plus their offsets
/// under one delay, they keep the frames' spacing across the bound, D/22
/// apart, from the second block's first frame on.
#[test]
fn test_reblocked_output_keeps_spacing() {
    let d = ms(2200);
    let mut sim = Simulation::new(windowed(), None, d);
    sim.run(6, &[d]);
    let (shown, _) = present(&sim.maps);
    // One output: the maps that came at one time.
    let output: Vec<usize> = (0..sim.maps.len())
        .filter(|&i| sim.maps[i].arrived == sim.maps[62].arrived)
        .collect();
    let blocks: Vec<usize> = output
        .iter()
        .map(|&i| sim.maps[i].stamp.block.index)
        .collect();
    assert_eq!(blocks, [vec![1; 8], vec![2; 14]].concat());
    let first = sim
        .maps
        .iter()
        .position(|m| m.stamp.block.index == 1)
        .unwrap();
    for i in first + 1..sim.maps.len() {
        let captured = sim.maps[i].stamp.captured_at() - sim.maps[i - 1].stamp.captured_at();
        assert_eq!(captured, ms(100));
        assert_eq!(shown[i].at - shown[i - 1].at, captured, "map {i}");
    }
}

/// An overrun through to the display: the processor takes 1.5·D over block
/// 2. Its maps come D/2 late: the first late map is shown at once, and L
/// grows by its lateness at once; no map after block 3's is late. Then D
/// settles, L's target with it, and L falls to the target, at most half a
/// frame gap a block, so no two maps are ever closer than half their
/// frames' gap; every frame has its map, in order (the frame the resample
/// replaced never went in).
#[test]
fn test_overrun_presentation() {
    let d = ms(2200);
    let mut times = vec![d; 60];
    times[2] = d * 3 / 2;
    let mut sim = Simulation::new(windowed(), None, d);
    sim.run(60, &times);
    // In order, one frame each but the one the resample replaced.
    let ids: Vec<usize> = sim.maps.iter().map(|m| m.id).collect();
    assert!(ids.windows(2).all(|w| w[1] > w[0]));
    assert_eq!(*ids.last().unwrap() + 1 - ids.len(), 1);
    let (shown, clock) = present(&sim.maps);
    let late: Vec<usize> = (0..shown.len()).filter(|&i| shown[i].late).collect();
    assert!(!late.is_empty());
    assert!(
        late.iter().all(|&i| sim.maps[i].stamp.block.index <= 3),
        "{late:?}"
    );
    let first_late = late[0];
    let before = shown[first_late - 1].latency;
    assert!(shown[first_late].latency >= before + ms(900), "{before:?}");
    assert_eq!(shown[first_late].at, sim.maps[first_late].arrived);
    for i in 1..shown.len() {
        let captured = sim.maps[i].stamp.captured_at() - sim.maps[i - 1].stamp.captured_at();
        assert!(shown[i].at - shown[i - 1].at >= captured / 2, "map {i}");
    }
    // D settles near its steady value; L reaches its target and holds.
    let last = sim.maps.last().unwrap().stamp.block;
    assert!(last.window_time - d < ms(10), "{last:?}");
    assert_eq!(clock.delay(), Some(last.delay));
    let tail: Vec<Duration> = shown[shown.len() - 100..]
        .iter()
        .map(|s| s.latency)
        .collect();
    assert!(
        tail.iter().all(|&l| l - (2 * d + 8 * d / 22) < ms(40)),
        "{tail:?}"
    );
}
