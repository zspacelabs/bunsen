//! # Dense prediction models
//!
//! [`DensePredictionModel`]: a backbone's feature maps at several strides, a
//! pyramid fusion over the tapped ones, and heads ([`DenseHead`]: per-level
//! towers, one map, or a fusion of its own and heads over it), each returning
//! its named sets of raw maps. [`DensePredictionStructureConfig`] builds it,
//! and [`DensePredictionMeta`] answers the same questions of both.
//!
//! `testing` (behind the `testing` feature) holds `toy_conv` and
//! `toy_dense_structure`, the toy dense models tests build on.

mod model;
#[cfg(any(test, feature = "testing"))]
pub mod testing;

pub use model::*;
