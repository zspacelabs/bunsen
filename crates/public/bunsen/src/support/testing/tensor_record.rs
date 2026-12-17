//! Compact fixtures of reference tensors.
use burn::Tensor;
use serde::Deserialize;

use crate::support::testing::{
    NamedTolerance,
    TestBackend,
    tensor_to_vec_as,
};

/// A reference tensor, recorded compactly: its shape, two sums, and every
/// `stride`-th element of its row-major flattening.
///
/// The fixture form for a reference implementation's output too large to
/// commit whole: a model's activations recorded by a Python reference, say.
/// The samples catch a wrong value anywhere along the flattening; the sums
/// catch a systematic drift the samples straddle.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct TensorRecord {
    /// The shape.
    pub shape: Vec<usize>,

    /// The sum of every element.
    pub sum: f64,

    /// The sum of every element's magnitude.
    pub abs_sum: f64,

    /// The sampling stride.
    pub stride: usize,

    /// Elements `0, stride, 2 * stride, ...`.
    pub samples: Vec<f64>,
}

impl TensorRecord {
    /// The element count the shape implies.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// The sample count the shape and stride imply.
    pub fn expected_samples(&self) -> usize {
        self.numel().div_ceil(self.stride)
    }

    /// The largest absolute difference between `actual` and the recorded
    /// samples, and the element it is at: what a tolerance is measured
    /// against.
    ///
    /// # Panics
    /// On a different shape.
    pub fn max_abs_error<const D: usize>(
        &self,
        actual: Tensor<D>,
    ) -> SampleError {
        assert_eq!(actual.dims().to_vec(), self.shape, "shape");
        self.worst(&self.values(actual))
    }

    /// Asserts `actual` is the recorded tensor, within `tolerance` on its
    /// backend: with `tolerance`'s `(rtol, atol)` there
    /// ([`NamedTolerance::rel_abs_on`]), within `atol + rtol * |x|` per
    /// sample, and within `rtol * abs_sum + atol` on each sum.
    ///
    /// With [`TOLERANCE_REPORT_ENV`](super::TOLERANCE_REPORT_ENV) set, the
    /// comparison of the samples goes into the tolerance report, at the
    /// caller's location.
    ///
    /// # Returns
    /// The largest absolute sample difference
    /// ([`max_abs_error`](Self::max_abs_error)), for a test to report what
    /// it measured.
    ///
    /// # Panics
    /// On a different shape, or any value out of tolerance; the message names
    /// `what`, the worst sample, its index, and the tolerance.
    #[track_caller]
    pub fn assert_matches<const D: usize>(
        &self,
        what: &str,
        actual: Tensor<D>,
        tolerance: NamedTolerance,
    ) -> SampleError {
        assert_eq!(actual.dims().to_vec(), self.shape, "{what}: shape");
        let device = actual.device();
        let backend = TestBackend::of(&device);
        let (rtol, atol) = tolerance.rel_abs_on(backend);
        let values = self.values(actual);
        #[cfg(feature = "std")]
        self.report(&device, &values, &tolerance);

        let mut worst = (0.0f64, 0usize);
        for (k, expected) in self.samples.iter().enumerate() {
            let got = values[k * self.stride] as f64;
            let excess = (got - expected).abs() - (atol + rtol * expected.abs());
            if excess > worst.0 {
                worst = (excess, k);
            }
        }
        let (excess, k) = worst;
        assert!(
            excess <= 0.0,
            "{what}: sample {k} (element {}) is {} where the reference has {} \
             ({} on {backend:?}: rtol {rtol:e}, atol {atol:e})",
            k * self.stride,
            values[k * self.stride],
            self.samples[k],
            tolerance.name,
        );

        let sum: f64 = values.iter().map(|&v| v as f64).sum();
        let abs_sum: f64 = values.iter().map(|&v| (v as f64).abs()).sum();
        for (name, got, expected) in [("sum", sum, self.sum), ("abs_sum", abs_sum, self.abs_sum)] {
            assert!(
                (got - expected).abs() <= rtol * self.abs_sum + atol,
                "{what}: {name} is {got} where the reference has {expected} \
                 ({} on {backend:?}: rtol {rtol:e}, atol {atol:e})",
                tolerance.name,
            );
        }
        self.worst(&values)
    }

    /// The samples' comparison, into the tolerance report: each sample in
    /// the form [`assert_matches`](Self::assert_matches) holds it, and the
    /// sums' shares of theirs.
    #[cfg(feature = "std")]
    #[track_caller]
    fn report(
        &self,
        device: &burn::tensor::Device,
        values: &[f32],
        tolerance: &NamedTolerance,
    ) {
        if !super::ToleranceReportEntry::is_asked_for() {
            return;
        }
        let (rtol, atol) = tolerance.rel_abs_on(TestBackend::of(device));
        let sum: f64 = values.iter().map(|&v| v as f64).sum();
        let abs_sum: f64 = values.iter().map(|&v| (v as f64).abs()).sum();
        let sums_used = [(sum, self.sum), (abs_sum, self.abs_sum)]
            .into_iter()
            .map(|(got, expected)| {
                super::tolerance_report::share((got - expected).abs(), rtol * self.abs_sum + atol)
            })
            .fold(0.0, f64::max);
        let actual: Vec<f32> = values.iter().step_by(self.stride).copied().collect();
        let expected: Vec<f32> = self.samples.iter().map(|&x| x as f32).collect();
        super::tolerance_report::record_values(
            device,
            &actual,
            &expected,
            Some(tolerance),
            super::tolerance_report::PairForm::Sum,
            sums_used,
        );
    }

    /// `actual`'s values, row-major.
    fn values<const D: usize>(
        &self,
        actual: Tensor<D>,
    ) -> Vec<f32> {
        tensor_to_vec_as::<f32, _>(&actual)
    }

    /// The largest absolute sample difference in `values`.
    fn worst(
        &self,
        values: &[f32],
    ) -> SampleError {
        let mut worst = SampleError {
            abs: 0.0,
            element: 0,
        };
        for (k, expected) in self.samples.iter().enumerate() {
            let abs = (values[k * self.stride] as f64 - expected).abs();
            if abs > worst.abs {
                worst = SampleError {
                    abs,
                    element: k * self.stride,
                };
            }
        }
        worst
    }
}

/// A sample's distance from its recorded value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleError {
    /// The absolute difference.
    pub abs: f64,

    /// The element of the row-major flattening it is at.
    pub element: usize,
}

impl core::fmt::Display for SampleError {
    fn fmt(
        &self,
        f: &mut core::fmt::Formatter<'_>,
    ) -> core::fmt::Result {
        write!(f, "{:.1e} at element {}", self.abs, self.element)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        burner::device::BackendSet,
        support::testing::{
            ROUNDING,
            cpu_device,
        },
    };

    /// A record matches the tensor it describes with no error, and refuses one
    /// scaled by 1%.
    #[test]
    fn test_matches_and_refuses() {
        let record = TensorRecord {
            shape: vec![2, 3],
            sum: 15.0,
            abs_sum: 15.0,
            stride: 2,
            samples: vec![0.0, 2.0, 4.0],
        };
        assert_eq!(record.expected_samples(), 3);
        let tensor = || Tensor::<2>::from_data([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], &cpu_device());
        let exact = record.assert_matches("t", tensor(), ROUNDING);
        assert_eq!(exact.abs, 0.0);
        let off =
            std::panic::catch_unwind(|| record.assert_matches("t", tensor() * 1.01, ROUNDING));
        assert!(off.is_err());
        // A tolerance is resolved on the tensor's backend.
        let loose = NamedTolerance::new("t", 1e-6, 1e-6).on_set(BackendSet::CPU, 2e-2, 0.0);
        record.assert_matches("t", tensor() * 1.01, loose);
    }

    /// The largest sample difference is measured, at its element; values
    /// between the samples do not count.
    #[test]
    fn test_max_abs_error() {
        let record = TensorRecord {
            shape: vec![2, 3],
            sum: 15.0,
            abs_sum: 15.0,
            stride: 2,
            samples: vec![0.0, 2.0, 4.0],
        };
        let device = cpu_device();
        let near = Tensor::<2>::from_data([[0.0, 9.0, 2.25], [3.0, 3.5, 5.0]], &device);
        let error = record.max_abs_error(near);
        assert_eq!(error.abs, 0.5);
        assert_eq!(error.element, 4);
        assert_eq!(error.to_string(), "5.0e-1 at element 4");

        let tensor = Tensor::<2>::from_data([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], &device);
        assert_eq!(
            record.max_abs_error(tensor),
            SampleError {
                abs: 0.0,
                element: 0
            }
        );
    }
}
