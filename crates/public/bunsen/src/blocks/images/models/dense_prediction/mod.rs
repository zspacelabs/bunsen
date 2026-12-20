//! # Dense prediction models
//!
//! [`DensePredictionModel`]: a backbone's feature maps at several strides, a
//! pyramid fusion over the tapped ones, and heads ([`DenseHead`]: per-level
//! towers, one map, or a fusion of its own and heads over it), each returning
//! its named sets of raw maps. [`DensePredictionStructureConfig`] builds it,
//! and [`DensePredictionMeta`] answers the same questions of both.
//!
//! The backbone ([`DenseBackbone`]) is a headless conv net (its stage maps),
//! or a headless vision encoder ([`VisionEncoderDenseBackbone`]: each
//! transformer layer's patch tokens as a map, through the final norm when
//! asked, the prefix tokens dropped). Its
//! [`input_multiple`](DenseBackbone::input_multiple) is the input rule:
//! each side a multiple of a conv net's coarsest stride, or of a vision
//! encoder's patch size.
//!
//! Level and set strides are exact rationals, `num_rational::Ratio<usize>`
//! (re-exported as `bunsen::public::num_rational`): a backbone's are whole,
//! a map finer than a whole stride is at a fraction (`7/2`).
//!
//! `testing` (behind the `testing` feature) holds `toy_conv`,
//! `toy_dense_structure`, `toy_vision_encoder` and
//! `toy_vision_encoder_dense_structure`, the toy dense models tests build on.

mod model;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
mod vision_encoder_backbone;

pub use model::*;
pub use vision_encoder_backbone::*;
