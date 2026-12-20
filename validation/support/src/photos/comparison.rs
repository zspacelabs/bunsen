//! A check's values against the reference's, under a [`NamedTolerance`].

use bunsen::support::testing::{
    NamedTolerance,
    TestBackend,
};
use burn::tensor::Device;

/// How `actual` compares with `expected` under a tolerance, value by value
/// ([`compare`]): the worst value, where it is, and how many are out.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Comparison {
    /// The worst difference, in the terms the tolerance bounds on the
    /// backend: `|a - e| / |e|` under a relative bound (one without an
    /// absolute part), `|a - e|` otherwise. A NaN's is infinite.
    pub worst: f32,
    /// Where the worst is; the first of equals.
    pub at: usize,
    /// The bunsen value there.
    pub actual: f32,
    /// The reference's value there.
    pub expected: f32,
    /// How many are out of the tolerance.
    pub misses: usize,
}

/// `actual` against `expected` under `tolerance` on `device`'s backend,
/// value by value: a value is within it when `|a - e| <= absolute +
/// relative * |e|`, in f32 (the tolerance's pair narrowed to f32). A NaN
/// never is. The comparison goes into the tolerance report, when one is
/// asked for ([`NamedTolerance::report_comparison`]), at the caller's
/// location.
///
/// # Panics
/// When the lengths differ, or the report asked for cannot be written.
#[track_caller]
pub fn compare(
    actual: &[f32],
    expected: &[f32],
    tolerance: &NamedTolerance,
    device: &Device,
) -> Comparison {
    assert_eq!(actual.len(), expected.len(), "{}: lengths", tolerance.name);
    tolerance.report_comparison(actual, expected, device);
    let (relative, absolute) = tolerance.rel_abs_on(TestBackend::of(device));
    let (relative, absolute) = (relative as f32, absolute as f32);
    let mut out = Comparison::default();
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        let difference = (a - e).abs();
        let d = if absolute == 0.0 {
            difference / e.abs()
        } else {
            difference
        };
        let d = if d.is_nan() { f32::INFINITY } else { d };
        if d > out.worst || i == 0 {
            (out.worst, out.at, out.actual, out.expected) = (d, i, *a, *e);
        }
        let within = difference <= absolute + relative * e.abs();
        out.misses += usize::from(!within);
    }
    out
}

#[cfg(test)]
mod tests {
    use bunsen::support::testing::cpu_device;

    use super::*;

    /// An absolute tolerance's worst is the largest `|a - e|`, and a value
    /// is out past `absolute + relative * |e|`; a NaN is out, and its
    /// difference infinite.
    #[test]
    fn test_compare_absolute() {
        const T: NamedTolerance = NamedTolerance::new("t", 0.5, 0.25);
        let device = cpu_device();
        let c = compare(&[1.0, 2.5, 5.0], &[1.0, 2.0, 3.0], &T, &device);
        assert_eq!(
            c,
            Comparison {
                worst: 2.0,
                at: 2,
                actual: 5.0,
                expected: 3.0,
                misses: 1,
            }
        );
        let c = compare(&[1.0, f32::NAN], &[1.0, 2.0], &T, &device);
        assert_eq!((c.worst, c.at, c.misses), (f32::INFINITY, 1, 1));
        assert_eq!(compare(&[], &[], &T, &device), Comparison::default());
    }

    /// A relative tolerance's worst is the largest `|a - e| / |e|`, the
    /// first of equals; a value is out past `relative * |e|`.
    #[test]
    fn test_compare_relative() {
        const T: NamedTolerance = NamedTolerance::new("t", 0.1, 0.0);
        let device = cpu_device();
        let c = compare(
            &[1.05, 22.0, 9.0, 2.4],
            &[1.0, 20.0, 10.0, 2.0],
            &T,
            &device,
        );
        assert_eq!(
            c,
            Comparison {
                worst: (2.4f32 - 2.0) / 2.0,
                at: 3,
                actual: 2.4,
                expected: 2.0,
                misses: 1,
            }
        );
        let c = compare(&[2.0, 4.0], &[1.0, 2.0], &T, &device);
        assert_eq!((c.worst, c.at, c.misses), (1.0, 0, 2));
    }

    /// The tolerance resolves on the device's backend.
    #[test]
    fn test_compare_on_the_backend() {
        const T: NamedTolerance =
            NamedTolerance::new("t", 0.0, 1e-3).on_backend(TestBackend::Flex, 0.0, 1.0);
        let c = compare(&[1.5], &[1.0], &T, &cpu_device());
        assert_eq!(c.misses, 0);
    }
}
