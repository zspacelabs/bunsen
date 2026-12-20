//! Test helpers for the live parts: a clock that moves only when told.

use std::{
    sync::{
        Arc,
        Mutex,
        PoisonError,
    },
    time::{
        Duration,
        Instant,
    },
};

use crate::video::LiveClock;

/// A [`LiveClock`] that moves only when told: [`advance`](Self::advance),
/// or a [`sleep_until`](LiveClock::sleep_until), which jumps to its time
/// at once. Its clones share one time.
#[derive(Clone, Debug)]
pub struct LiveManualClock {
    now: Arc<Mutex<Instant>>,
}

impl Default for LiveManualClock {
    fn default() -> Self {
        Self::new(Instant::now())
    }
}

impl LiveManualClock {
    /// A clock at `start`.
    pub fn new(start: Instant) -> Self {
        Self {
            now: Arc::new(Mutex::new(start)),
        }
    }

    /// Moves the clock `by` on.
    pub fn advance(
        &self,
        by: Duration,
    ) {
        *self.now.lock().unwrap_or_else(PoisonError::into_inner) += by;
    }
}

impl LiveClock for LiveManualClock {
    fn now(&self) -> Instant {
        *self.now.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Jumps to `time`, unless the clock is past it.
    fn sleep_until(
        &self,
        time: Instant,
    ) {
        let mut now = self.now.lock().unwrap_or_else(PoisonError::into_inner);
        *now = (*now).max(time);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The manual clock moves only when advanced or slept, never back; its
    /// clones share its time.
    #[test]
    fn test_manual_clock() {
        let start = Instant::now();
        let clock = LiveManualClock::new(start);
        let shared = clock.clone();
        assert_eq!(clock.now(), start);
        clock.advance(Duration::from_millis(5));
        assert_eq!(shared.now(), start + Duration::from_millis(5));
        shared.sleep_until(start + Duration::from_millis(9));
        assert_eq!(clock.now(), start + Duration::from_millis(9));
        clock.sleep_until(start);
        assert_eq!(clock.now(), start + Duration::from_millis(9));
    }
}
