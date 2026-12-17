//! `TensorMatcher`: a tensor's shape, dtype and values.

use alloc::{
    boxed::Box,
    format,
    string::String,
    vec,
    vec::Vec,
};

use burn::{
    prelude::Tensor,
    tensor::DType,
};
use googletest::{
    description::Description,
    matcher::{
        Matcher,
        MatcherBase,
        MatcherResult,
    },
};

use crate::{
    burner::tensor::TensorDataCheckExt,
    support::testing::{
        DeviceTolerance,
        IDENTICAL,
        common_assertions::report,
        matching::assert_summarized,
    },
};

/// One clause of a [`TensorMatcher`].
enum Clause<const D: usize> {
    Shape([usize; D]),
    DType(DType),
    Close {
        expected: Box<Tensor<D>>,
        tolerance: Box<dyn DeviceTolerance + Send + Sync>,
        what: &'static str,
    },
    Finite,
    InRange(f64, f64),
}

/// A matcher on a `Tensor<D>`, built fluently: its shape, its dtype, its
/// values against another tensor's, finiteness, a range. A check reports
/// every clause that missed, not the first; with
/// [`valid_prefix`](Self::valid_prefix) the value clauses compare only each
/// item's valid frames.
///
/// The fluent twin of [`assert_tensors_close`](crate::support::testing::assert_tensors_close):
/// one expression states the shape, the dtype and the values, and a failure
/// lists every miss. Like it, each value comparison is recorded in the
/// tolerance report when one is asked for
/// ([`TOLERANCE_REPORT_ENV`](crate::support::testing::TOLERANCE_REPORT_ENV)).
///
/// It is a googletest [`Matcher`] on `&Tensor<D>`, so it composes with
/// googletest's matchers. Check a tensor with [`assert`](Self::assert) rather
/// than `assert_that!`: a failure then describes the tensor by its dims, dtype
/// and value range, where `assert_that!` prints burn's `Debug` of it, its
/// handle.
///
/// ```
/// use bunsen::support::testing::{
///     ROUNDING,
///     cpu_device,
///     matching::TensorMatcher,
/// };
/// use burn::tensor::{
///     DType,
///     Tensor,
/// };
///
/// let device = cpu_device();
/// let want =
///     Tensor::<2>::from_data([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], &device);
/// // A padded batch: item 0 is valid for 2 positions, item 1 for 1.
/// let got =
///     Tensor::<2>::from_data([[1.0, 2.0, 0.0], [4.0, 0.0, 0.0]], &device);
///
/// TensorMatcher::close_to(&want, ROUNDING)
///     .dtype(DType::F32)
///     .finite()
///     .valid_prefix(1, &[2, 1])
///     .named("the padded batch")
///     .assert(&got);
///
/// // Whole: three values differ, and the 4 is outside the range.
/// let misses = TensorMatcher::close_to(&want, ROUNDING)
///     .in_range(0.0, 3.0)
///     .misses(&got);
/// assert_eq!(misses.len(), 2, "{misses:?}");
/// ```
pub struct TensorMatcher<const D: usize> {
    what: Option<String>,
    clauses: Vec<Clause<D>>,
    valid: Option<(usize, Vec<usize>)>,
}

impl<const D: usize> Default for TensorMatcher<D> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const D: usize> TensorMatcher<D> {
    /// A matcher with no clauses.
    pub fn new() -> Self {
        Self {
            what: None,
            clauses: Vec::new(),
            valid: None,
        }
    }

    /// Values within `tolerance` of `expected`'s, which also fixes the shape.
    pub fn close_to(
        expected: &Tensor<D>,
        tolerance: impl DeviceTolerance + Send + Sync + 'static,
    ) -> Self {
        Self::new().with_close(expected, tolerance, "close to")
    }

    /// Values equal to `expected`'s: moved or copied values.
    pub fn equal_to(expected: &Tensor<D>) -> Self {
        Self::new().with_close(expected, IDENTICAL, "equal to")
    }

    fn with_close(
        mut self,
        expected: &Tensor<D>,
        tolerance: impl DeviceTolerance + Send + Sync + 'static,
        what: &'static str,
    ) -> Self {
        self.clauses.push(Clause::Shape(expected.dims()));
        self.clauses.push(Clause::Close {
            expected: Box::new(expected.clone()),
            tolerance: Box::new(tolerance),
            what,
        });
        self
    }

    /// The shape is `dims`.
    pub fn shape(
        mut self,
        dims: [usize; D],
    ) -> Self {
        self.clauses.push(Clause::Shape(dims));
        self
    }

    /// The dtype is `dtype`.
    pub fn dtype(
        mut self,
        dtype: DType,
    ) -> Self {
        self.clauses.push(Clause::DType(dtype));
        self
    }

    /// Every value is finite.
    pub fn finite(mut self) -> Self {
        self.clauses.push(Clause::Finite);
        self
    }

    /// Every value is in `low..=high`.
    pub fn in_range(
        mut self,
        low: f64,
        high: f64,
    ) -> Self {
        self.clauses.push(Clause::InRange(low, high));
        self
    }

    /// The value clauses compare, for each item `b` (axis 0), only its first
    /// `lengths[b]` positions on `axis`: past them a padded batch's values mean
    /// nothing.
    pub fn valid_prefix(
        mut self,
        axis: usize,
        lengths: &[usize],
    ) -> Self {
        assert!(
            axis > 0 && axis < D,
            "a valid prefix on axis {axis} of a rank-{D} tensor"
        );
        self.valid = Some((axis, lengths.to_vec()));
        self
    }

    /// A name for the tensor, which a failure leads with.
    pub fn named(
        mut self,
        what: impl Into<String>,
    ) -> Self {
        self.what = Some(what.into());
        self
    }

    /// The views the value clauses compare: the whole tensor, or each item's
    /// valid prefix.
    fn views(
        &self,
        tensor: &Tensor<D>,
    ) -> Vec<(String, Tensor<D>)> {
        match &self.valid {
            None => vec![(String::new(), tensor.clone())],
            Some((axis, lengths)) => lengths
                .iter()
                .enumerate()
                .map(|(b, &n)| {
                    let item = tensor.clone().slice_dim(0, b..b + 1).slice_dim(*axis, 0..n);
                    (format!("item {b} (..{n}): "), item)
                })
                .collect(),
        }
    }

    /// Every clause's miss, as a line; empty when `actual` matches. A wrong
    /// shape is reported alone: the value clauses are not run.
    pub fn misses(
        &self,
        actual: &Tensor<D>,
    ) -> Vec<String> {
        self.evaluate(actual, false)
    }

    /// Every clause's miss; with `record`, each value comparison also goes
    /// to the tolerance report, at the caller's location.
    #[track_caller]
    fn evaluate(
        &self,
        actual: &Tensor<D>,
        record: bool,
    ) -> Vec<String> {
        let mut misses = Vec::new();
        let dims = actual.dims();
        let mut shape_ok = true;
        for clause in &self.clauses {
            match clause {
                Clause::Shape(want) if dims != *want => {
                    shape_ok = false;
                    misses.push(format!("dims were {dims:?}, not {want:?}"));
                }
                Clause::DType(want) if actual.dtype() != *want => {
                    misses.push(format!("dtype was {:?}, not {want:?}", actual.dtype()));
                }
                _ => {}
            }
        }
        if !shape_ok {
            return misses;
        }
        let device = actual.device();
        let actual_views = self.views(actual);
        for clause in &self.clauses {
            match clause {
                Clause::Close {
                    expected,
                    tolerance,
                    what,
                } => {
                    let named = tolerance.named();
                    let tolerance = tolerance.on(&device);
                    for ((at, a), (_, e)) in actual_views.iter().zip(self.views(expected)) {
                        let (a, e) = (a.to_data_as::<f32>(), e.to_data_as::<f32>());
                        if record {
                            report(&device, &a, &e, named);
                        }
                        if let Err(err) = a.try_assert_approx_eq::<f32>(&e, tolerance, false) {
                            misses.push(format!("{at}not {what} the expected values: {err:#}"));
                        }
                    }
                }
                Clause::Finite => {
                    for (at, a) in &actual_views {
                        let values = a.to_data_as::<f32>();
                        let bad = values.iter::<f32>().filter(|v| !v.is_finite()).count();
                        if bad > 0 {
                            misses.push(format!("{at}{bad} values are not finite"));
                        }
                    }
                }
                Clause::InRange(low, high) => {
                    for (at, a) in &actual_views {
                        let values = a.to_data_as::<f32>();
                        let outside: Vec<f32> = values
                            .iter::<f32>()
                            .filter(|&v| !(*low..=*high).contains(&f64::from(v)))
                            .collect();
                        if !outside.is_empty() {
                            misses.push(format!(
                                "{at}{} values are outside {low}..={high}, the first {}",
                                outside.len(),
                                outside[0]
                            ));
                        }
                    }
                }
                _ => {}
            }
        }
        misses
    }

    /// Asserts that `actual` matches.
    ///
    /// # Panics
    /// When any clause misses. The message names the tensor
    /// ([`named`](Self::named)), lists the clauses, describes the tensor by
    /// its dims, dtype and value range, and lists every miss.
    #[track_caller]
    pub fn assert(
        &self,
        actual: &Tensor<D>,
    ) {
        assert_summarized(
            self.what.as_deref().unwrap_or("the tensor"),
            actual,
            &summary(actual),
            self,
        );
    }

    fn clause_descriptions(&self) -> Vec<String> {
        self.clauses
            .iter()
            .map(|clause| match clause {
                Clause::Shape(dims) => format!("dims {dims:?}"),
                Clause::DType(dtype) => format!("dtype {dtype:?}"),
                Clause::Close { what, .. } => format!("values {what} a reference"),
                Clause::Finite => String::from("finite values"),
                Clause::InRange(low, high) => format!("values in {low}..={high}"),
            })
            .collect()
    }
}

impl<const D: usize> MatcherBase for TensorMatcher<D> {}

impl<'a, const D: usize> Matcher<&'a Tensor<D>> for TensorMatcher<D> {
    /// Runs every clause; each value comparison is recorded in the tolerance
    /// report, at the location of the assertion that runs the matcher.
    #[track_caller]
    fn matches(
        &self,
        actual: &'a Tensor<D>,
    ) -> MatcherResult {
        self.evaluate(actual, true).is_empty().into()
    }

    fn describe(
        &self,
        matcher_result: MatcherResult,
    ) -> Description {
        let what = self.what.as_deref().unwrap_or("a tensor");
        let head = match matcher_result {
            MatcherResult::Match => format!("is {what} with"),
            MatcherResult::NoMatch => format!("is not {what} with"),
        };
        Description::new().text(head).nested(
            self.clause_descriptions()
                .into_iter()
                .collect::<Description>()
                .bullet_list(),
        )
    }

    fn explain_match(
        &self,
        actual: &'a Tensor<D>,
    ) -> Description {
        let misses = self.misses(actual);
        if misses.is_empty() {
            return "which matches every clause".into();
        }
        Description::new()
            .text("which misses")
            .nested(misses.into_iter().collect::<Description>().bullet_list())
    }
}

/// A tensor by what a failure needs to read: its dims, its dtype, the range
/// and mean of its finite values, and how many are not finite.
fn summary<const D: usize>(tensor: &Tensor<D>) -> String {
    let data = tensor.to_data_as::<f32>();
    let (mut low, mut high, mut sum, mut n, mut bad) =
        (f32::INFINITY, f32::NEG_INFINITY, 0.0, 0, 0);
    for v in data.iter::<f32>() {
        if v.is_finite() {
            low = low.min(v);
            high = high.max(v);
            sum += f64::from(v);
            n += 1;
        } else {
            bad += 1;
        }
    }
    let mut text = format!("dims {:?}, dtype {:?}", tensor.dims(), tensor.dtype());
    if n > 0 {
        text.push_str(&format!(
            ", values in {low}..={high}, mean {}",
            sum / n as f64
        ));
    }
    if bad > 0 {
        text.push_str(&format!(", {bad} not finite"));
    }
    text
}

#[cfg(test)]
mod tests {
    use burn::tensor::{
        Tolerance,
        s,
    };

    use super::*;
    use crate::support::testing::{
        ROUNDING,
        cpu_device,
    };

    fn t(values: [[f32; 3]; 2]) -> Tensor<2> {
        Tensor::from_data(values, &cpu_device())
    }

    /// Each clause passes on a tensor that meets it: closeness, dtype,
    /// finiteness, range, equality, and shape.
    #[test]
    fn test_matches() {
        let x = t([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        TensorMatcher::close_to(&x, ROUNDING)
            .dtype(DType::F32)
            .finite()
            .in_range(1.0, 6.0)
            .named("x")
            .assert(&x);
        TensorMatcher::equal_to(&x).assert(&x.clone());
        assert!(TensorMatcher::new().shape([2, 3]).matches(&x).is_match());
    }

    /// Every clause that misses is reported.
    #[test]
    fn test_every_miss_is_reported() {
        let x = t([[1.0, 2.0, 3.0], [4.0, 5.0, f32::NAN]]);
        let misses = TensorMatcher::close_to(&t([[1.0, 2.0, 3.0]; 2]), Tolerance::absolute(1e-3))
            .dtype(DType::BF16)
            .finite()
            .in_range(0.0, 4.0)
            .misses(&x);
        assert_eq!(misses.len(), 4, "{misses:#?}");
        assert!(misses[0].starts_with("dtype was F32, not BF16"));
        assert!(misses[1].starts_with("not close to the expected values"));
        assert_eq!(misses[2], "1 values are not finite");
        assert!(misses[3].starts_with("2 values are outside 0..=4"));
    }

    /// A wrong shape stops the value clauses.
    #[test]
    #[should_panic(expected = "dims were [2, 3], not [1, 3]")]
    fn test_shape_stops_the_values() {
        let x = t([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        TensorMatcher::equal_to(&x.clone().slice(s![0..1, ..]))
            .named("y")
            .assert(&x);
    }

    /// A failure describes the tensor by its dims, dtype and values, not by
    /// burn's `Debug` of it.
    #[test]
    #[should_panic(
        expected = "Value of: z\nExpected: is z with\n  * dims [2, 3]\n  * values in \
                               0..=4\nActual: dims [2, 3], dtype F32, values in 1..=6, mean \
                               3.5,\n  which misses\n"
    )]
    fn test_a_failure_summarizes_the_tensor() {
        TensorMatcher::new()
            .shape([2, 3])
            .in_range(0.0, 4.0)
            .named("z")
            .assert(&t([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]));
    }

    /// Past each item's valid prefix, values may differ.
    #[test]
    fn test_valid_prefix() {
        let got = t([[1.0, 2.0, 9.0], [4.0, 8.0, 9.0]]);
        let want = t([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        TensorMatcher::equal_to(&want)
            .valid_prefix(1, &[2, 1])
            .assert(&got);
        let misses = TensorMatcher::equal_to(&want)
            .valid_prefix(1, &[2, 2])
            .misses(&got);
        assert_eq!(misses.len(), 1);
        assert!(misses[0].starts_with("item 1 (..2): "), "{misses:?}");
    }
}
