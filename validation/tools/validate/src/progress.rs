//! A run's progress lines: how far it is, and how long it has left.
//!
//! A run prints one line, to stderr, when each crate is built, once when the
//! plan of test targets is known, after each target's `cargo test`, and once
//! at the end. Each line is whole (no carriage-return redraw, no colour) and
//! starts with [`PREFIX`], so a log the run is redirected to can be followed
//! and grepped (`^\[validate\] `):
//!
//! ```text
//! [validate] build 1/2; generation-model-validation on wgpu ok in 3m10s; elapsed 3m10s
//! [validate] 0/48 (0%); start: 7 targets; elapsed 4m01s; eta ~31m
//! [validate] 12/48 (25%); target 3/7 generation-model-validation --lib on wgpu ok in 41s; elapsed 8m02s; eta ~23m
//! [validate] 48/48 (100%); done: 7 targets, 0 failed; elapsed 39m10s
//! ```
//!
//! The counts are tests, the percentage the tests run of those chosen, and
//! `elapsed` the time since the run began, its builds included. `eta` is the
//! time the targets not yet run should take: each test what it took in an
//! earlier run, from the [`Timings`] file; a test with no time there what the
//! tests run so far took on average (before any has, what the tests with a
//! time took on average); `?` when there is nothing to go by.

use std::{
    collections::BTreeMap,
    env,
    fs,
    path::{
        Path,
        PathBuf,
    },
    time::Duration,
};

use serde::{
    Deserialize,
    Serialize,
};

use crate::run::PROFILE;

/// What every progress line starts with.
pub const PREFIX: &str = "[validate]";

/// The seconds each test took when last run, by [`test_key`], kept between
/// runs in [`Timings::path`].
///
/// A test's time is its share of its target's `cargo test`: the target's
/// seconds over its tests. A run with the same tests of a target as the last
/// one is estimated at that run's time exactly; one with a subset, at those
/// tests' shares.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Timings {
    /// Seconds, by [`test_key`].
    #[serde(default)]
    tests: BTreeMap<String, f64>,
}

/// A test's key in the [`Timings`]: the backend it ran on, its package, its
/// target (`cuda_bf16` for a bf16 check), and its path.
pub fn test_key(
    backend: &str,
    package: &str,
    target: &str,
    test: &str,
) -> String {
    format!("{backend} {package} {target} {test}")
}

impl Timings {
    /// Where the timings are kept: `timings.json` in the `validate` cargo
    /// profile's directory of the validation workspace's target directory
    /// (`CARGO_TARGET_DIR`, else `validation/target`).
    pub fn path(validation: &Path) -> PathBuf {
        let target = env::var_os("CARGO_TARGET_DIR")
            .map(|dir| validation.join(dir))
            .unwrap_or_else(|| validation.join("target"));
        target.join(PROFILE).join("timings.json")
    }

    /// The timings at `path`: none when it is missing or unreadable.
    pub fn load(path: &Path) -> Timings {
        fs::read_to_string(path)
            .map(|text| Timings::parse(&text))
            .unwrap_or_default()
    }

    /// The timings `text` writes: none when it does not parse, and no
    /// negative time.
    pub fn parse(text: &str) -> Timings {
        let mut timings: Timings = serde_json::from_str(text).unwrap_or_default();
        timings.tests.retain(|_, s| s.is_finite() && *s >= 0.0);
        timings
    }

    /// Writes the timings to `path`, through a file beside it renamed into
    /// place, so an interrupted write leaves the last one whole.
    pub fn save(
        &self,
        path: &Path,
    ) -> Result<(), String> {
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        let partial = path.with_extension("json.partial");
        fs::write(&partial, text).map_err(|e| format!("{}: {e}", partial.display()))?;
        fs::rename(&partial, path).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The seconds the test `key` took when last run.
    pub fn get(
        &self,
        key: &str,
    ) -> Option<f64> {
        self.tests.get(key).copied()
    }

    /// Records that the tests `keys`, run together, took `seconds`: each its
    /// share.
    pub fn record(
        &mut self,
        keys: &[String],
        seconds: f64,
    ) {
        let share = seconds / keys.len().max(1) as f64;
        for key in keys {
            self.tests.insert(key.clone(), share);
        }
    }
}

/// A duration as `41s`, `8m02s` or `1h05m09s`, to the second.
pub fn format_duration(seconds: f64) -> String {
    let s = seconds.max(0.0).round() as u64;
    match (s / 3600, s / 60 % 60, s % 60) {
        (0, 0, s) => format!("{s}s"),
        (0, m, s) => format!("{m}m{s:02}s"),
        (h, m, s) => format!("{h}h{m:02}m{s:02}s"),
    }
}

/// An estimate as `~45s`, `~23m` or `~1h05m`, to the minute past one; `?`
/// for none.
pub fn format_eta(seconds: Option<f64>) -> String {
    let Some(seconds) = seconds else {
        return "?".to_string();
    };
    let s = seconds.max(0.0).round() as u64;
    if s < 60 {
        return format!("~{s}s");
    }
    let minutes = (s + 30) / 60;
    match (minutes / 60, minutes % 60) {
        (0, m) => format!("~{m}m"),
        (h, m) => format!("~{h}h{m:02}m"),
    }
}

/// `done` of `total`, in whole percent, rounded down; 100 of nothing.
pub fn percent(
    done: usize,
    total: usize,
) -> usize {
    (done * 100).checked_div(total).unwrap_or(100)
}

/// How far a run of test targets is.
#[derive(Debug)]
pub struct Progress {
    /// Each target's tests' seconds in the [`Timings`], in run order: `None`
    /// for a test with none.
    targets: Vec<Vec<Option<f64>>>,

    /// The targets run.
    targets_done: usize,

    /// The tests run.
    tests_done: usize,

    /// What the targets run took, in seconds.
    seconds_done: f64,
}

impl Progress {
    /// A run of `targets`, each its tests' seconds in the [`Timings`].
    pub fn new(targets: Vec<Vec<Option<f64>>>) -> Progress {
        Progress {
            targets,
            targets_done: 0,
            tests_done: 0,
            seconds_done: 0.0,
        }
    }

    fn tests(&self) -> usize {
        self.targets.iter().map(Vec::len).sum()
    }

    /// The seconds a test with no time in the [`Timings`] is taken to take:
    /// the mean of the tests run, else of the tests with a time.
    fn fallback(&self) -> Option<f64> {
        if self.tests_done > 0 {
            return Some(self.seconds_done / self.tests_done as f64);
        }
        let known: Vec<f64> = self.targets.iter().flatten().flatten().copied().collect();
        (!known.is_empty()).then(|| known.iter().sum::<f64>() / known.len() as f64)
    }

    /// The seconds the targets not yet run should take; `None` with nothing
    /// to go by.
    pub fn eta(&self) -> Option<f64> {
        let fallback = self.fallback();
        self.targets[self.targets_done..]
            .iter()
            .flatten()
            .map(|s| s.or(fallback))
            .sum()
    }

    /// `[validate] 12/48 (25%)`: the line's head.
    fn head(&self) -> String {
        let (done, total) = (self.tests_done, self.tests());
        format!("{PREFIX} {done}/{total} ({}%)", percent(done, total))
    }

    /// The line once the targets are known: `what` is `start`, or what
    /// stands for it.
    pub fn start_line(
        &self,
        what: &str,
        elapsed: Duration,
    ) -> String {
        format!(
            "{}; {what}: {} targets; elapsed {}; eta {}",
            self.head(),
            self.targets.len(),
            format_duration(elapsed.as_secs_f64()),
            format_eta(self.eta())
        )
    }

    /// Marks the next target run, `label` (its package, selection and
    /// backend), in `took`; its line.
    pub fn target_done(
        &mut self,
        label: &str,
        ok: bool,
        took: Duration,
        elapsed: Duration,
    ) -> String {
        self.tests_done += self.targets[self.targets_done].len();
        self.targets_done += 1;
        self.seconds_done += took.as_secs_f64();
        format!(
            "{}; target {}/{} {label} {} in {}; elapsed {}; eta {}",
            self.head(),
            self.targets_done,
            self.targets.len(),
            if ok { "ok" } else { "FAILED" },
            format_duration(took.as_secs_f64()),
            format_duration(elapsed.as_secs_f64()),
            format_eta(self.eta())
        )
    }

    /// The line at the end, `failed` of the targets having failed.
    pub fn done_line(
        &self,
        failed: usize,
        elapsed: Duration,
    ) -> String {
        format!(
            "{}; done: {} targets, {failed} failed; elapsed {}",
            self.head(),
            self.targets_done,
            format_duration(elapsed.as_secs_f64())
        )
    }
}

/// The line when the `i`th of `n` builds, of `package` on `backend`, is done
/// in `took`.
pub fn build_line(
    i: usize,
    n: usize,
    package: &str,
    backend: &str,
    took: Duration,
    elapsed: Duration,
) -> String {
    format!(
        "{PREFIX} build {i}/{n}; {package} on {backend} ok in {}; elapsed {}",
        format_duration(took.as_secs_f64()),
        format_duration(elapsed.as_secs_f64())
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_duration() {
        assert_eq!(format_duration(0.0), "0s");
        assert_eq!(format_duration(41.4), "41s");
        assert_eq!(format_duration(59.6), "1m00s");
        assert_eq!(format_duration(482.0), "8m02s");
        assert_eq!(format_duration(3909.0), "1h05m09s");
        assert_eq!(format_duration(-3.0), "0s");
    }

    #[test]
    fn test_format_eta() {
        assert_eq!(format_eta(None), "?");
        assert_eq!(format_eta(Some(45.0)), "~45s");
        assert_eq!(format_eta(Some(1380.0)), "~23m");
        assert_eq!(format_eta(Some(1409.0)), "~23m");
        assert_eq!(format_eta(Some(1411.0)), "~24m");
        assert_eq!(format_eta(Some(3590.0)), "~1h00m");
        assert_eq!(format_eta(Some(3909.0)), "~1h05m");
    }

    #[test]
    fn test_percent() {
        assert_eq!(percent(0, 48), 0);
        assert_eq!(percent(12, 48), 25);
        assert_eq!(percent(47, 48), 97);
        assert_eq!(percent(48, 48), 100);
        assert_eq!(percent(0, 0), 100);
    }

    /// No history: `eta ?` until a target has run, then the run's mean per
    /// test.
    #[test]
    fn test_eta_without_history() {
        let mut progress = Progress::new(vec![vec![None; 2], vec![None; 3]]);
        assert_eq!(progress.eta(), None);
        assert_eq!(
            progress.start_line("start", Duration::from_secs(70)),
            "[validate] 0/5 (0%); start: 2 targets; elapsed 1m10s; eta ?"
        );
        let line = progress.target_done(
            "toy --lib on wgpu",
            true,
            Duration::from_secs(20),
            Duration::from_secs(90),
        );
        assert_eq!(progress.eta(), Some(30.0));
        assert_eq!(
            line,
            "[validate] 2/5 (40%); target 1/2 toy --lib on wgpu ok in 20s; \
             elapsed 1m30s; eta ~30s"
        );
        let line = progress.target_done(
            "toy --test cuda_bf16 on cuda",
            false,
            Duration::from_secs(5),
            Duration::from_secs(95),
        );
        assert_eq!(progress.eta(), Some(0.0));
        assert!(line.contains(" FAILED in 5s;"), "{line}");
        assert_eq!(
            progress.done_line(1, Duration::from_secs(95)),
            "[validate] 5/5 (100%); done: 2 targets, 1 failed; elapsed 1m35s"
        );
    }

    /// History: the targets' recorded times, a test without one at the
    /// recorded tests' mean before any target has run, the run's after.
    #[test]
    fn test_eta_with_history() {
        let mut progress =
            Progress::new(vec![vec![Some(10.0), Some(20.0)], vec![Some(60.0), None]]);
        // The unknown test at the recorded mean, 30.
        assert_eq!(progress.eta(), Some(120.0));
        progress.target_done("a", true, Duration::from_secs(40), Duration::ZERO);
        // The unknown test at the run's mean, 20.
        assert_eq!(progress.eta(), Some(80.0));
    }

    #[test]
    fn test_timings() {
        let mut timings = Timings::default();
        let keys = vec![
            test_key("wgpu", "toy", "toy", "greedy::a"),
            test_key("wgpu", "toy", "toy", "greedy::b"),
        ];
        timings.record(&keys, 30.0);
        assert_eq!(timings.get("wgpu toy toy greedy::a"), Some(15.0));
        let text = serde_json::to_string(&timings).unwrap();
        assert_eq!(Timings::parse(&text).get(&keys[1]), Some(15.0));

        // A corrupt or foreign file is no timings, never an error.
        assert_eq!(Timings::parse("{not json").tests.len(), 0);
        assert_eq!(Timings::parse("[1, 2]").tests.len(), 0);
        assert_eq!(Timings::parse(r#"{"tests": {"a": "x"}}"#).tests.len(), 0);
        assert_eq!(Timings::parse(r#"{"tests": {"a": -1.0}}"#).tests.len(), 0);
        assert_eq!(Timings::parse("{}").tests.len(), 0);
        assert_eq!(
            Timings::load(Path::new("/nonexistent/timings.json"))
                .tests
                .len(),
            0
        );
    }
}
