//! [`LiveClock`]: the time a live run's pacing reads and waits on.

use std::{
    fmt,
    time::Instant,
};

/// The time a live run's pacing reads and waits on: the system's monotonic
/// clock ([`LiveSystemClock`]), or a test's
/// ([`LiveManualClock`](crate::video::testing::LiveManualClock)), which
/// moves only when told and never sleeps.
pub trait LiveClock: fmt::Debug + Send + Sync {
    /// The time now.
    fn now(&self) -> Instant;

    /// Waits until `time`; returns at once when it is past.
    fn sleep_until(
        &self,
        time: Instant,
    );
}

/// The system's monotonic clock: [`Instant::now`], and a thread sleep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LiveSystemClock;

impl LiveClock for LiveSystemClock {
    fn now(&self) -> Instant {
        Instant::now()
    }

    fn sleep_until(
        &self,
        time: Instant,
    ) {
        let wait = time.saturating_duration_since(Instant::now());
        if !wait.is_zero() {
            std::thread::sleep(wait);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    /// The system clock moves on, and a wait for a past time returns at
    /// once.
    #[test]
    fn test_system_clock() {
        let clock = LiveSystemClock;
        let start = clock.now();
        clock.sleep_until(start - Duration::from_secs(1));
        clock.sleep_until(start + Duration::from_millis(2));
        assert!(clock.now() >= start + Duration::from_millis(2));
    }
}
