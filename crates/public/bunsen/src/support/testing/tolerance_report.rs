//! The opt-in report of what each tolerance comparison observed.

use core::panic::Location;
use std::{
    fs::OpenOptions,
    io::Write,
};

use burn::tensor::{
    Device,
    Tolerance,
};

use crate::support::testing::{
    NamedTolerance,
    REORDER,
    ROUNDING,
    TOY,
    TestBackend,
};

/// The environment variable naming the file the report appends to.
pub const TOLERANCE_REPORT_ENV: &str = "BUNSEN_TEST_TOLERANCE_REPORT";

/// With [`TOLERANCE_REPORT_ENV`] set, appends one tab-separated line for a
/// comparison of `actual` against `expected` at `tolerance`: the caller's
/// location, the backend, the tolerance (its `Debug`), the element count, the
/// largest difference, whether every pair passes [`ROUNDING`], [`REORDER`]
/// and [`TOY`] (their base values) with ten times headroom, and the relative
/// tolerance an absolute floor of `1e-4`, `1e-3` and `1e-2` would each need.
/// Unset, it does nothing.
#[track_caller]
pub(super) fn record(
    device: &Device,
    actual: &[f32],
    expected: &[f32],
    tolerance: Tolerance<f32>,
) {
    let Some(path) = std::env::var_os(TOLERANCE_REPORT_ENV) else {
        return;
    };
    let location = Location::caller();
    let max_diff = actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max);
    let headroom = |named: NamedTolerance| {
        let (relative, absolute) = named.rel_abs.default_value();
        let tight = Tolerance::<f32>::rel_abs(relative / 10.0, absolute / 10.0);
        actual.len() == expected.len()
            && actual
                .iter()
                .zip(expected)
                .all(|(&a, &e)| tight.approx_eq(a, e))
    };
    // The relative tolerance each absolute floor needs: the largest
    // `|a - e| / max(|a|, |e|)` over the pairs the floor does not cover.
    let needed = |floor: f32| {
        actual
            .iter()
            .zip(expected)
            .filter(|&(a, e)| (a - e).abs() >= floor)
            .map(|(a, e)| (a - e).abs() / a.abs().max(e.abs()))
            .fold(0.0f32, f32::max)
    };
    let line = format!(
        "{}:{}\t{:?}\t{:?}\t{}\t{:e}\t{}\t{}\t{}\t{:e}\t{:e}\t{:e}\n",
        location.file(),
        location.line(),
        TestBackend::of(device),
        tolerance,
        actual.len(),
        max_diff,
        headroom(ROUNDING),
        headroom(REORDER),
        headroom(TOY),
        needed(1e-4),
        needed(1e-3),
        needed(1e-2),
    );
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = file.write_all(line.as_bytes());
    }
}

/// With [`TOLERANCE_REPORT_ENV`] set, appends one line for a
/// [`NamedBound`](super::NamedBound) check of `measured` against `bound` on
/// `device`'s backend: the caller's location, the backend, the bound (its name
/// and value), the count `1`, and the measurement. Unset, it does nothing.
#[track_caller]
pub(super) fn record_bound(
    device: &Device,
    name: &str,
    bound: f64,
    measured: f64,
) {
    let Some(path) = std::env::var_os(TOLERANCE_REPORT_ENV) else {
        return;
    };
    let location = Location::caller();
    let line = format!(
        "{}:{}\t{:?}\tNamedBound {{ name: {name:?}, value: {bound:e} }}\t1\t{measured:e}\n",
        location.file(),
        location.line(),
        TestBackend::of(device),
    );
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = file.write_all(line.as_bytes());
    }
}
