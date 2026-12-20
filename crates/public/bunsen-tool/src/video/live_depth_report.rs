//! [`LiveDepthReport`]: what a live run measures.

use std::{
    collections::VecDeque,
    fmt,
    time::{
        Duration,
        Instant,
    },
};

use serde::Serialize;

use crate::video::LiveFrameCounts;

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

/// The count, mean, least and greatest of durations: a live run's shown-map
/// intervals, or its latencies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct LiveDurationStats {
    /// The durations counted.
    pub count: usize,

    /// Their sum.
    pub total: Duration,

    /// The least; none before one.
    pub min: Option<Duration>,

    /// The greatest; none before one.
    pub max: Option<Duration>,
}

impl LiveDurationStats {
    /// Counts `duration`.
    pub fn observe(
        &mut self,
        duration: Duration,
    ) {
        self.count += 1;
        self.total += duration;
        self.min = Some(self.min.map_or(duration, |min| min.min(duration)));
        self.max = Some(self.max.map_or(duration, |max| max.max(duration)));
    }

    /// The mean; none before one.
    pub fn mean(&self) -> Option<Duration> {
        (self.count > 0).then(|| self.total / u32::try_from(self.count).unwrap_or(u32::MAX))
    }
}

impl fmt::Display for LiveDurationStats {
    /// `mean (min, max)`, or `-` before one.
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        match (self.mean(), self.min, self.max) {
            (Some(mean), Some(min), Some(max)) => {
                write!(f, "{mean:.1?} (min {min:.1?}, max {max:.1?})")
            }
            _ => f.write_str("-"),
        }
    }
}

/// Where a live run's sampled frames went: every frame the sampler took
/// from the camera was taken by the driver, replaced by a resample, or
/// left over: `sampled == taken + resampled + left`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct LiveFlowCounts {
    /// The frames the sampler took from the camera: into blocks, and
    /// resampled.
    pub sampled: usize,

    /// The frames the driver took: each has its depth map.
    pub taken: usize,

    /// The frames that replaced a full block's last one at a late hand-over
    /// (each dropping the one it replaced).
    pub resampled: usize,

    /// The frames sampled and never taken: in a block at the stop. During a
    /// run, the frames in flight.
    pub left: usize,
}

/// A live run's warm-up: a block's frames, the first camera frame repeated,
/// run twice before the pacing starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct LiveWarmUp {
    /// The first run: the kernels compiled, and its output discarded.
    pub cold: Duration,

    /// The second run, warm: the window processing time D0 the pacing
    /// starts from.
    pub window_time: Duration,
}

/// What a live run did, over the run or a span of it: the maps shown, the
/// pacing's estimates, the frames' flow, and the shown maps' spacing and
/// latency.
///
/// Its [`Display`](fmt::Display) is the line `-v` logs: every 5 s over the
/// span, and at the end over the run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct LiveDepthReport {
    /// The pictures shown: a depth map each.
    pub shown: usize,

    /// The maps that came after their time, shown at once.
    pub late: usize,

    /// The seconds from the first picture to the last.
    pub seconds: f64,

    /// The warm-up, once run.
    pub warm_up: Option<LiveWarmUp>,

    /// The window processing time D, once estimated.
    pub window_time: Option<Duration>,

    /// The display's delay L, once a map is scheduled.
    pub delay: Option<Duration>,

    /// The sampled frames' flow.
    pub flow: LiveFlowCounts,

    /// The camera's frames: read, taken by the sampler, dropped.
    pub frames: LiveFrameCounts,

    /// The time between shown maps.
    pub interval: LiveDurationStats,

    /// The time from a map's frame's capture to its showing.
    pub latency: LiveDurationStats,
}

impl LiveDepthReport {
    /// The pictures a second, over the span.
    pub fn rate(&self) -> Option<f64> {
        (self.shown > 1 && self.seconds > 0.0).then(|| (self.shown - 1) as f64 / self.seconds)
    }
}

impl fmt::Display for LiveDepthReport {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        let LiveFlowCounts {
            sampled,
            taken,
            resampled,
            left,
        } = self.flow;
        let or_dash =
            |d: Option<Duration>| d.map_or_else(|| "-".to_string(), |d| format!("{d:.1?}"));
        write!(
            f,
            "{} maps shown ({}/s), {} late; D {}, L {}; frames: {sampled} sampled, {taken} \
             taken, {resampled} resampled, {left} left; shown every {}; latency {}",
            self.shown,
            self.rate()
                .map_or_else(|| "-".to_string(), |r| format!("{r:.2}")),
            self.late,
            or_dash(self.window_time),
            or_dash(self.delay),
            self.interval,
            self.latency,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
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
            meter.tick(start + ms(100 * i));
        }
        assert!((meter.rate().unwrap() - 10.0).abs() < 1e-9);
        meter.tick(start + Duration::from_secs(60));
        assert_eq!(meter.rate(), None);
    }

    /// The stats: nothing before a duration, then the count, mean, least and
    /// greatest; printed as `mean (min, max)`.
    #[test]
    fn test_duration_stats() {
        let mut stats = LiveDurationStats::default();
        assert_eq!((stats.mean(), stats.min, stats.max), (None, None, None));
        assert_eq!(stats.to_string(), "-");
        for d in [ms(30), ms(10), ms(20)] {
            stats.observe(d);
        }
        assert_eq!(stats.count, 3);
        assert_eq!(
            (stats.mean(), stats.min, stats.max),
            (Some(ms(20)), Some(ms(10)), Some(ms(30)))
        );
        assert_eq!(stats.to_string(), "20.0ms (min 10.0ms, max 30.0ms)");
    }

    /// The report's line: every measure, a dash where none is known.
    #[test]
    fn test_report_line() {
        let mut report = LiveDepthReport::default();
        assert_eq!(
            report.to_string(),
            "0 maps shown (-/s), 0 late; D -, L -; frames: 0 sampled, 0 taken, 0 resampled, 0 \
             left; shown every -; latency -"
        );
        report.shown = 11;
        report.seconds = 2.0;
        report.late = 1;
        report.window_time = Some(ms(440));
        report.delay = Some(ms(1040));
        report.flow = LiveFlowCounts {
            sampled: 14,
            taken: 11,
            resampled: 1,
            left: 2,
        };
        report.interval.observe(ms(200));
        report.latency.observe(ms(1040));
        assert_eq!(
            report.to_string(),
            "11 maps shown (5.00/s), 1 late; D 440.0ms, L 1.0s; frames: 14 sampled, 11 taken, 1 \
             resampled, 2 left; shown every 200.0ms (min 200.0ms, max 200.0ms); latency 1.0s \
             (min 1.0s, max 1.0s)"
        );
    }
}
