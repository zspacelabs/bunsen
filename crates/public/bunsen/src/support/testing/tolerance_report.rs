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
/// largest difference, and whether every pair passes [`ROUNDING`], [`REORDER`]
/// and [`TOY`] (their base values) with ten times headroom. Unset, it does
/// nothing.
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
        let (relative, absolute) = named.rel_abs;
        let tight = Tolerance::<f32>::rel_abs(relative / 10.0, absolute / 10.0);
        actual.len() == expected.len()
            && actual
                .iter()
                .zip(expected)
                .all(|(&a, &e)| tight.approx_eq(a, e))
    };
    let line = format!(
        "{}:{}\t{:?}\t{:?}\t{}\t{:e}\t{}\t{}\t{}\n",
        location.file(),
        location.line(),
        TestBackend::of(device),
        tolerance,
        actual.len(),
        max_diff,
        headroom(ROUNDING),
        headroom(REORDER),
        headroom(TOY),
    );
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = file.write_all(line.as_bytes());
    }
}
