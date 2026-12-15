//! `ValueMismatch`: a verification found values that differ.

use alloc::{
    borrow::Cow,
    format,
    string::String,
    vec::Vec,
};
use core::fmt;

use crate::errors::{
    BunsenCause,
    BunsenErrorCategory,
};

/// A verification found values that differ from what was expected: tensor
/// data against a reference, an audit stream against its baseline, a shape
/// against its contract.
///
/// As a [`BunsenCause`], its category is
/// [`Mismatch`](BunsenErrorCategory::Mismatch), blamed on the
/// [`Resource`](crate::errors::BunsenBlame::Resource): the values checked
/// differ from the expectation, which the check enforces. A
/// [`ShapeContract`](Self::ShapeContract) mismatch is a
/// [`Constraint`](BunsenErrorCategory::Constraint) instead, blamed on the
/// [`Caller`](crate::errors::BunsenBlame::Caller): a shape contract is a
/// stated rule of the code that checks it. The differing values are the
/// error's [details](BunsenCause::details).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum ValueMismatch {
    /// The data types differ.
    DType {
        /// The actual dtype, as printed.
        actual: String,
        /// The expected dtype, as printed.
        expected: String,
    },

    /// The quantization schemes differ, or only one side is quantized.
    Quantization {
        /// The actual scheme, as printed.
        actual: String,
        /// The expected scheme, as printed.
        expected: String,
    },

    /// The shapes differ.
    Shape {
        /// The actual shape.
        actual: Vec<usize>,
        /// The expected shape.
        expected: Vec<usize>,
    },

    /// A shape does not match a
    /// [`ShapeContract`](crate::contracts::ShapeContract): the failure its
    /// `try_` checks report.
    ///
    /// The contract is a pattern, not one shape, so it is kept as printed;
    /// [`ShapeContract`'s error messages](crate::contracts::ShapeContract#error-messages)
    /// describe each field.
    ShapeContract {
        /// The actual shape.
        actual: Vec<usize>,
        /// The contract's pattern, as printed:
        /// `[..., height=(h_wins*window), color]`.
        contract: String,
        /// The first term that failed and why, or the rank that does not fit:
        /// `8 !~ height=(h_wins*window) :: No integer solution.`
        failure: String,
        /// Every name bound when the match stopped, in the contract's index
        /// order.
        bindings: Vec<(String, usize)>,
    },

    /// Some values differ.
    Values {
        /// How many values differ.
        count: usize,
        /// How many values were compared.
        total: usize,
        /// The first differences, one line each.
        first: Vec<String>,
    },

    /// Any other difference a verification reports: a summary line, and
    /// details.
    Other {
        /// One line.
        summary: String,
        /// Multi-line evidence, if any.
        details: Option<String>,
    },
}

impl fmt::Display for ValueMismatch {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        match self {
            Self::DType { actual, expected } => {
                write!(f, "data types differ: {actual} != {expected}")
            }
            Self::Quantization { actual, expected } => {
                write!(f, "quantization differs: {actual} != {expected}")
            }
            Self::Shape { actual, expected } => {
                write!(f, "shapes differ: {actual:?} != {expected:?}")
            }
            Self::ShapeContract { failure, .. } => {
                write!(f, "shape does not match its contract: {failure}")
            }
            Self::Values { count, total, .. } => {
                write!(f, "{count} of {total} values differ")
            }
            Self::Other { summary, .. } => f.write_str(summary),
        }
    }
}

impl core::error::Error for ValueMismatch {}

impl BunsenCause for ValueMismatch {
    fn category(&self) -> BunsenErrorCategory {
        match self {
            Self::ShapeContract { .. } => BunsenErrorCategory::Constraint,
            _ => BunsenErrorCategory::Mismatch,
        }
    }

    fn details(&self) -> Option<Cow<'_, str>> {
        match self {
            Self::ShapeContract {
                actual,
                contract,
                bindings,
                ..
            } => {
                let bindings = bindings
                    .iter()
                    .map(|(name, value)| format!("\"{name}\": {value}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                Some(Cow::Owned(format!(
                    "Actual:\n  {actual:?}\nContract:\n  {contract}\nBindings:\n  {{{bindings}}}"
                )))
            }
            Self::Values { count, first, .. } if !first.is_empty() => {
                let mut text = first.join("\n");
                if *count > first.len() {
                    text.push_str(&format!("\n... and {} more", count - first.len()));
                }
                Some(Cow::Owned(text))
            }
            Self::Other {
                details: Some(details),
                ..
            } => Some(Cow::Borrowed(details)),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::{
        string::ToString,
        vec,
    };

    use super::*;
    use crate::errors::{
        BunsenBlame,
        BunsenError,
    };

    /// A `Values` mismatch is a `Mismatch` error blamed on the resource,
    /// counting the differing values, its details listing the first ones and
    /// counting the rest; the error still carries it.
    #[test]
    fn test_values_details() {
        let m = ValueMismatch::Values {
            count: 7,
            total: 100,
            first: vec!["[0]: 1 != 2".to_string(), "[3]: 4 != 5".to_string()],
        };
        let e: BunsenError = m.clone().into();
        assert_eq!(e.category(), BunsenErrorCategory::Mismatch);
        assert_eq!(e.blame(), BunsenBlame::Resource);
        assert_eq!(e.to_string(), "7 of 100 values differ");
        assert_eq!(
            e.details(),
            Some("[0]: 1 != 2\n[3]: 4 != 5\n... and 5 more")
        );
        assert_eq!(e.find::<ValueMismatch>(), Some(&m));
    }

    /// A mismatch with nothing more to say than its line has no details;
    /// `Other` carries its own.
    #[test]
    fn test_details_by_variant() {
        let shape = ValueMismatch::Shape {
            actual: vec![1, 2],
            expected: vec![2, 1],
        };
        assert_eq!(BunsenError::from(shape).details(), None);
        let other = ValueMismatch::Other {
            summary: "streams differ".to_string(),
            details: Some("event 3: a != b".to_string()),
        };
        assert_eq!(BunsenError::from(other).details(), Some("event 3: a != b"));
    }

    /// A shape that breaks its contract broke a stated rule: a `Constraint`
    /// blamed on the caller, the failing term in its message, the shape,
    /// contract and bindings in its details.
    #[test]
    fn test_shape_contract_is_a_constraint() {
        let e: BunsenError = ValueMismatch::ShapeContract {
            actual: vec![6, 5],
            contract: "[n, n]".to_string(),
            failure: "5 !~ n :: Value MissMatch.".to_string(),
            bindings: vec![("n".to_string(), 6)],
        }
        .into();
        assert_eq!(e.category(), BunsenErrorCategory::Constraint);
        assert_eq!(e.blame(), BunsenBlame::Caller);
        assert_eq!(
            e.to_string(),
            "shape does not match its contract: 5 !~ n :: Value MissMatch."
        );
        assert_eq!(
            e.details(),
            Some("Actual:\n  [6, 5]\nContract:\n  [n, n]\nBindings:\n  {\"n\": 6}")
        );
    }
}
