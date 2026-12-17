//! The opt-in report of what each tolerance check observed.

use alloc::{
    format,
    string::{
        String,
        ToString,
    },
    vec::Vec,
};
use core::panic::Location;
use std::{
    fs::OpenOptions,
    io::Write,
    path::Path,
};

use burn::tensor::{
    Device,
    Tolerance,
};
use serde::{
    Deserialize,
    Serialize,
};

use crate::{
    errors::{
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
        WithOkOrPanic,
        sys_at,
    },
    support::testing::{
        NamedTolerance,
        REORDER,
        ROUNDING,
        TOY,
        TestBackend,
    },
};

/// The environment variable naming the file the report appends to.
pub const TOLERANCE_REPORT_ENV: &str = "BUNSEN_TEST_TOLERANCE_REPORT";

/// One check in the tolerance report: where it ran, the test that ran it,
/// and what it measured against what it allowed.
///
/// The report is a file of these, one JSON object per line, appended by
/// the tolerance checks when [`TOLERANCE_REPORT_ENV`] names it
/// ([`append`](Self::append)) and read back whole
/// ([`read_report`](Self::read_report)). The tensor assertions,
/// [`TensorRecord::assert_matches`](super::TensorRecord::assert_matches),
/// [`NamedBound::assert_holds`](super::NamedBound::assert_holds) and
/// [`NamedTolerance::report_comparison`] each append one; a check of its own
/// appends what it measured through [`new`](Self::new) and `append`.
///
/// A check is named by its tolerance's [`name`](NamedTolerance::name), and
/// placed by the test that ran it: `package` and `binary` are the test
/// binary's, as cargo or nextest runs it, and `test` is the name of the
/// thread the check ran on, which the Rust test harness names after the
/// test's path (`greedy::qwen3_0_6b`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToleranceReportEntry {
    /// The check's caller, `file:line`.
    pub location: String,

    /// The package of the test binary (`CARGO_PKG_NAME` as the binary runs),
    /// if set.
    pub package: Option<String>,

    /// The test binary's target name: its file name without cargo's hash
    /// suffix (`cuda_bf16`, or the package's library as
    /// `generation_model_validation`).
    pub binary: Option<String>,

    /// The name of the thread the check ran on: the test's path, under the
    /// Rust test harness.
    pub test: Option<String>,

    /// The backend the check ran on, as [`TestBackend`]'s `Debug` spells it
    /// (`Cuda`, `WgpuVulkan`).
    pub backend: String,

    /// The tolerance's or bound's name; `None` for a bare [`Tolerance`].
    pub name: Option<String>,

    /// What the check measured, and against what.
    pub measurement: ToleranceMeasurement,
}

/// What one check in the tolerance report measured, and against what.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ToleranceMeasurement {
    /// Values compared pair by pair under a relative and an absolute
    /// tolerance.
    Values {
        /// The `(relative, absolute)` pair held, where the check named it;
        /// `None` for a bare [`Tolerance`].
        rel_abs: Option<(f64, f64)>,

        /// How many pairs.
        count: usize,

        /// The largest `|actual - expected|`.
        max_abs: f64,

        /// The largest share of its allowance any pair takes, in the
        /// check's own form of the pair (`1.0` is at the tolerance); `None`
        /// for a bare [`Tolerance`].
        used: Option<f64>,

        /// Whether every pair is within [`ROUNDING`]'s base value with ten
        /// times headroom.
        within_rounding: bool,

        /// The same for [`REORDER`].
        within_reorder: bool,

        /// The same for [`TOY`].
        within_toy: bool,

        /// The relative tolerance an absolute floor of `1e-4`, `1e-3` and
        /// `1e-2` would each need: the largest `|a - e| / max(|a|, |e|)`
        /// over the pairs the floor does not cover.
        relative_needed: [f64; 3],
    },

    /// One measurement held to a bound, at most the bound.
    Bound {
        /// The bound on the backend.
        bound: f64,

        /// The measurement.
        measured: f64,
    },

    /// A greedy decode held to a reference's tokens, step by step: a step
    /// may part from the reference's token where the reference's top-1
    /// minus top-2 margin is under `bound`.
    NearTie {
        /// The near-tie margin on the backend.
        bound: f64,

        /// How many steps were compared.
        steps: usize,

        /// How many parted from the reference's token.
        parted: usize,

        /// The largest margin a step parted at; `None` when none parted.
        largest_parting_margin: Option<f64>,
    },
}

impl ToleranceMeasurement {
    /// How much of its allowance the check took: [`Values`](Self::Values)'
    /// `used`; a [`Bound`](Self::Bound)'s measurement over its bound; a
    /// [`NearTie`](Self::NearTie)'s largest parting margin over its bound.
    /// `1.0` is at the allowance. `None` when nothing is known of it (a bare
    /// [`Tolerance`], a decode where no step parted); `0.0` for a
    /// measurement of `0`, and infinite for any other under a zero
    /// allowance.
    pub fn used(&self) -> Option<f64> {
        match *self {
            Self::Values { used, .. } => used,
            Self::Bound { bound, measured } => Some(share(measured, bound)),
            Self::NearTie {
                bound,
                largest_parting_margin,
                ..
            } => largest_parting_margin.map(|margin| share(margin, bound)),
        }
    }
}

/// `measured` over `allowed`: `0` for a zero measurement, infinite for any
/// other (a NaN too) under a zero allowance.
pub(super) fn share(
    measured: f64,
    allowed: f64,
) -> f64 {
    if measured == 0.0 {
        0.0
    } else if allowed > 0.0 && !measured.is_nan() {
        measured.abs() / allowed
    } else {
        f64::INFINITY
    }
}

impl ToleranceReportEntry {
    /// An entry for a check at the caller's location on `device`'s backend,
    /// in the running test: its package, binary and thread name.
    #[track_caller]
    pub fn new(
        device: &Device,
        name: Option<&str>,
        measurement: ToleranceMeasurement,
    ) -> Self {
        let location = Location::caller();
        Self {
            location: format!("{}:{}", location.file(), location.line()),
            package: std::env::var("CARGO_PKG_NAME").ok(),
            binary: std::env::current_exe()
                .ok()
                .and_then(|exe| Some(binary_target(exe.file_stem()?.to_str()?).to_string())),
            test: std::thread::current().name().map(str::to_string),
            backend: format!("{:?}", TestBackend::of(device)),
            name: name.map(str::to_string),
            measurement,
        }
    }

    /// Whether a report is asked for: [`TOLERANCE_REPORT_ENV`] is set.
    pub fn is_asked_for() -> bool {
        std::env::var_os(TOLERANCE_REPORT_ENV).is_some()
    }

    /// Appends the entry, one line, to the file [`TOLERANCE_REPORT_ENV`]
    /// names; with it unset, does nothing.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    /// A [`Sys`](BunsenErrorCategory::Sys) error (or another category, by
    /// the `io::Error`) when the file cannot be opened or written.
    pub fn try_append(&self) -> BunsenResult<()> {
        let Some(path) = std::env::var_os(TOLERANCE_REPORT_ENV) else {
            return Ok(());
        };
        let mut line = serde_json::to_string(self)
            .or_category(BunsenErrorCategory::Invariant, "a tolerance report entry")?;
        line.push('\n');
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .and_then(|mut file| file.write_all(line.as_bytes()))
            .map_err(sys_at("append to the tolerance report", &path))
    }

    /// Appends the entry; see [`try_append`](Self::try_append).
    ///
    /// # Panics
    /// When the report asked for cannot be written: a run that asked for one
    /// fails rather than lose its measurements.
    pub fn append(&self) {
        self.try_append().ok_or_panic()
    }

    /// The entries of the report at `path`, in the order they were
    /// appended.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    /// A [`Sys`](BunsenErrorCategory::Sys) error (or another category, by the
    /// `io::Error`) when it cannot be read;
    /// [`Malformed`](BunsenErrorCategory::Malformed) for a line that is not an
    /// entry, which the message names.
    pub fn try_read_report(path: impl AsRef<Path>) -> BunsenResult<Vec<Self>> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(sys_at("read", path))?;
        text.lines()
            .enumerate()
            .filter(|(_, line)| !line.trim().is_empty())
            .map(|(i, line)| {
                serde_json::from_str(line).or_category_with(BunsenErrorCategory::Malformed, || {
                    format!(
                        "{} line {}: a tolerance report entry",
                        path.display(),
                        i + 1
                    )
                })
            })
            .collect()
    }

    /// The entries of the report at `path`; see
    /// [`try_read_report`](Self::try_read_report).
    ///
    /// # Panics
    /// When it cannot be read, or a line is not an entry.
    pub fn read_report(path: impl AsRef<Path>) -> Vec<Self> {
        Self::try_read_report(path).ok_or_panic()
    }
}

/// A test binary's target name from its file stem: the stem without cargo's
/// `-{16 hex digits}` suffix, where it has one.
fn binary_target(stem: &str) -> &str {
    match stem.rsplit_once('-') {
        Some((target, hash)) if hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()) => {
            target
        }
        _ => stem,
    }
}

/// Which form of a `(relative, absolute)` pair a check holds each value to.
#[derive(Clone, Copy, Debug)]
pub(super) enum PairForm {
    /// burn's [`Tolerance::approx_eq`]: `|a - e| < max(absolute, relative *
    /// max(|a|, |e|))`.
    Burn,
    /// `|a - e| <= absolute + relative * |e|`: a [`TensorRecord`](super::TensorRecord)'s
    /// samples, and [`NamedTolerance::report_comparison`].
    Sum,
}

impl PairForm {
    /// The share of its allowance under `(relative, absolute)` the pair
    /// `(a, e)` takes.
    fn used(
        self,
        (relative, absolute): (f64, f64),
        a: f32,
        e: f32,
    ) -> f64 {
        if a == e {
            return 0.0;
        }
        let (a, e) = (a as f64, e as f64);
        let allowed = match self {
            Self::Burn => absolute.max(relative * a.abs().max(e.abs())),
            Self::Sum => absolute + relative * e.abs(),
        };
        share((a - e).abs(), allowed)
    }
}

/// The [`ToleranceMeasurement::Values`] of `actual` against `expected`: with
/// `held`, the named pair and the form the check holds it in; `extra_used`,
/// any share the check takes beyond the pairs' (a record's sums).
pub(super) fn values(
    actual: &[f32],
    expected: &[f32],
    held: Option<((f64, f64), PairForm)>,
    extra_used: f64,
) -> ToleranceMeasurement {
    let pairs = || actual.iter().zip(expected);
    let max_abs = pairs().map(|(a, e)| (a - e).abs()).fold(0.0f32, f32::max);
    let used = held.map(|(rel_abs, form)| {
        pairs()
            .map(|(&a, &e)| form.used(rel_abs, a, e))
            .fold(extra_used, f64::max)
    });
    let headroom = |named: NamedTolerance| {
        let (relative, absolute) = named.rel_abs.default_value();
        let tight = Tolerance::<f32>::rel_abs(relative / 10.0, absolute / 10.0);
        actual.len() == expected.len() && pairs().all(|(&a, &e)| tight.approx_eq(a, e))
    };
    // The relative tolerance each absolute floor needs: the largest
    // `|a - e| / max(|a|, |e|)` over the pairs the floor does not cover.
    let needed = |floor: f32| {
        pairs()
            .filter(|&(a, e)| (a - e).abs() >= floor)
            .map(|(a, e)| (a - e).abs() / a.abs().max(e.abs()))
            .fold(0.0f32, f32::max) as f64
    };
    ToleranceMeasurement::Values {
        rel_abs: held.map(|(rel_abs, _)| rel_abs),
        count: actual.len(),
        max_abs: max_abs as f64,
        used,
        within_rounding: headroom(ROUNDING),
        within_reorder: headroom(REORDER),
        within_toy: headroom(TOY),
        relative_needed: [needed(1e-4), needed(1e-3), needed(1e-2)],
    }
}

/// With [`TOLERANCE_REPORT_ENV`] set, appends the comparison of `actual`
/// against `expected` on `device`'s backend under `named` (or a bare
/// tolerance), held in `form`, at the caller's location. Unset, it does
/// nothing.
#[track_caller]
pub(super) fn record_values(
    device: &Device,
    actual: &[f32],
    expected: &[f32],
    named: Option<&NamedTolerance>,
    form: PairForm,
    extra_used: f64,
) {
    if !ToleranceReportEntry::is_asked_for() {
        return;
    }
    let backend = TestBackend::of(device);
    let held = named.map(|n| (n.rel_abs_on(backend), form));
    ToleranceReportEntry::new(
        device,
        named.map(|n| n.name),
        values(actual, expected, held, extra_used),
    )
    .append();
}

/// With [`TOLERANCE_REPORT_ENV`] set, appends a
/// [`NamedBound`](super::NamedBound) check of `measured` against `bound` on
/// `device`'s backend, at the caller's location. Unset, it does nothing.
#[track_caller]
pub(super) fn record_bound(
    device: &Device,
    name: &str,
    bound: f64,
    measured: f64,
) {
    if !ToleranceReportEntry::is_asked_for() {
        return;
    }
    ToleranceReportEntry::new(
        device,
        Some(name),
        ToleranceMeasurement::Bound { bound, measured },
    )
    .append();
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::support::testing::cpu_device;

    /// An entry is one JSON line, and reads back as itself; the measurement
    /// is tagged by its kind.
    #[test]
    fn test_entry_round_trips_as_a_line() {
        let entry = ToleranceReportEntry::new(
            &cpu_device(),
            Some("near tie"),
            ToleranceMeasurement::NearTie {
                bound: 0.02,
                steps: 40,
                parted: 1,
                largest_parting_margin: Some(0.004),
            },
        );
        assert_eq!(entry.backend, "Flex");
        assert!(entry.location.contains("tolerance_report.rs:"), "{entry:?}");
        assert!(
            entry
                .test
                .as_deref()
                .is_some_and(|t| t.ends_with("test_entry_round_trips_as_a_line")),
            "{entry:?}"
        );
        let line = serde_json::to_string(&entry).unwrap();
        assert!(!line.contains('\n'));
        assert!(line.contains(r#""kind":"near_tie""#), "{line}");
        assert_eq!(
            serde_json::from_str::<ToleranceReportEntry>(&line).unwrap(),
            entry
        );
    }

    /// A report file reads back entry by entry; a line that is not one is
    /// malformed, by its line number.
    #[test]
    fn test_read_report() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("report.jsonl");
        let entry = ToleranceReportEntry::new(
            &cpu_device(),
            Some("gap"),
            ToleranceMeasurement::Bound {
                bound: 1e-3,
                measured: 2e-4,
            },
        );
        let line = serde_json::to_string(&entry).unwrap();
        std::fs::write(&path, format!("{line}\n\n{line}\n")).unwrap();
        assert_eq!(
            ToleranceReportEntry::read_report(&path),
            vec![entry.clone(), entry]
        );

        std::fs::write(&path, format!("{line}\nnot json\n")).unwrap();
        let err = ToleranceReportEntry::try_read_report(&path).unwrap_err();
        assert_eq!(err.category(), BunsenErrorCategory::Malformed);
        assert!(format!("{err}").contains("line 2"), "{err}");
    }

    /// A binary's target name drops cargo's hash, and only a hash.
    #[test]
    fn test_binary_target() {
        assert_eq!(binary_target("cuda_bf16-0123456789abcdef"), "cuda_bf16");
        assert_eq!(
            binary_target("generation_model_validation-fedcba9876543210"),
            "generation_model_validation"
        );
        assert_eq!(binary_target("my-tool"), "my-tool");
        assert_eq!(binary_target("tool-0123"), "tool-0123");
    }

    /// The share used: by the pair's form, the largest over the pairs and
    /// any extra; a bound's measurement over it; zero allowances.
    #[test]
    fn test_used() {
        let actual = [1.0f32, 2.0, 10.5];
        let expected = [1.0f32, 2.1, 10.0];
        // Sum form: 0.1 / (0.1 + 0.1 * 2.1) and 0.5 / (0.1 + 0.1 * 10).
        let ToleranceMeasurement::Values { used, max_abs, .. } =
            values(&actual, &expected, Some(((0.1, 0.1), PairForm::Sum)), 0.0)
        else {
            unreachable!()
        };
        assert!((used.unwrap() - 0.5 / 1.1).abs() < 1e-6, "{used:?}");
        assert!((max_abs - 0.5).abs() < 1e-6);
        // burn's form: 0.5 / max(0.1, 0.1 * 10.5).
        let m = values(&actual, &expected, Some(((0.1, 0.1), PairForm::Burn)), 0.0);
        assert!((m.used().unwrap() - 0.5 / 1.05).abs() < 1e-6, "{m:?}");
        // An extra share beyond the pairs', and a bare tolerance's none.
        let m = values(&actual, &expected, Some(((0.1, 0.1), PairForm::Sum)), 2.0);
        assert_eq!(m.used(), Some(2.0));
        assert_eq!(values(&actual, &expected, None, 0.0).used(), None);

        let bound = |bound, measured| ToleranceMeasurement::Bound { bound, measured };
        assert_eq!(bound(1e-2, 5e-3).used(), Some(0.5));
        assert_eq!(bound(0.0, 0.0).used(), Some(0.0));
        assert_eq!(bound(0.0, 1e-9).used(), Some(f64::INFINITY));
        assert_eq!(bound(1.0, f64::NAN).used(), Some(f64::INFINITY));
        let ties = |largest_parting_margin: Option<f64>| ToleranceMeasurement::NearTie {
            bound: 0.02,
            steps: 10,
            parted: usize::from(largest_parting_margin.is_some()),
            largest_parting_margin,
        };
        assert_eq!(ties(None).used(), None);
        assert_eq!(ties(Some(0.01)).used(), Some(0.5));
    }
}
