//! `SlicingError`: slices that do not fit a shape.

use alloc::{
    borrow::Cow,
    format,
    string::String,
    vec::Vec,
};

use burn::{
    prelude::Shape,
    tensor::Slice,
};

use crate::errors::{
    BunsenCause,
    BunsenErrorCategory,
};

/// Why a list of slices does not fit a tensor shape.
///
/// Returned by [`check_slices_bounds`](crate::zspace::check_slices_bounds).
/// Both variants hold the offending shape and slices, which are its
/// [details](BunsenCause::details). As a [`BunsenCause`], its category is
/// [`Constraint`](BunsenErrorCategory::Constraint), blamed on the
/// [`Caller`](crate::errors::BunsenBlame::Caller).
#[derive(Debug, Clone, thiserror::Error, PartialEq)]
pub enum SlicingError {
    /// A slice reaches outside its dimension.
    #[error("slices out of bounds: {msg}")]
    OutOfBounds {
        /// Message.
        msg: String,

        /// Shape.
        shape: Shape,

        /// Slices.
        slices: Vec<Slice>,
    },

    /// There are more slices than the shape has dimensions.
    #[error("slices of the wrong rank: {msg}")]
    InvalidRank {
        /// Message.
        msg: String,

        /// Shape.
        shape: Shape,

        /// Slices.
        slices: Vec<Slice>,
    },
}

impl BunsenCause for SlicingError {
    fn category(&self) -> BunsenErrorCategory {
        BunsenErrorCategory::Constraint
    }

    fn details(&self) -> Option<Cow<'_, str>> {
        let (Self::OutOfBounds { shape, slices, .. } | Self::InvalidRank { shape, slices, .. }) =
            self;
        Some(Cow::Owned(format!("shape: {shape}\nslices: {slices:?}")))
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::errors::{
        BunsenBlame,
        BunsenError,
    };

    /// A `SlicingError` converts to a `Constraint` blamed on the caller,
    /// with the shape and slices as its details, that still carries it.
    #[test]
    fn test_cause() {
        let shape = Shape::new([2, 3]);
        let slices = vec![Slice::new(4, None, 1)];
        let error = SlicingError::OutOfBounds {
            msg: "4 is past 2".into(),
            shape: shape.clone(),
            slices: slices.clone(),
        };
        let e = BunsenError::from(error.clone());
        assert_eq!(e.category(), BunsenErrorCategory::Constraint);
        assert_eq!(e.blame(), BunsenBlame::Caller);
        assert_eq!(e.message(), "slices out of bounds: 4 is past 2");
        assert_eq!(
            e.details(),
            Some(format!("shape: {shape}\nslices: {slices:?}").as_str())
        );
        assert_eq!(e.find::<SlicingError>(), Some(&error));
    }
}
