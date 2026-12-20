//! # Dense prediction models
//!
//! [`DensePredictionModel`]: a backbone's feature maps at several strides, a
//! pyramid fusion over the tapped ones (or over their reassemble), and heads
//! ([`DenseHead`]: per-level towers, one map, or a fusion of its own and
//! heads over it), each returning its named sets of raw maps.
//! [`DensePredictionStructureConfig`] builds it, and [`DensePredictionMeta`]
//! answers the same questions of both.
//!
//! The backbone ([`DenseBackbone`]) is a headless conv net (its stage maps),
//! or a headless vision encoder ([`VisionEncoderDenseBackbone`]: each
//! transformer layer's patch tokens as a map, through the final norm when
//! asked, the prefix tokens dropped). Its
//! [`input_multiple`](DenseBackbone::input_multiple) is the input rule:
//! each side a multiple of a conv net's coarsest stride, or of a vision
//! encoder's patch size.
//!
//! An optional reassemble
//! ([`PyramidReassemble`](crate::blocks::images::pyramid::PyramidReassemble))
//! sits between the taps and the fusion: each tapped map projected, then
//! resampled to its level's resolution, so maps of one stride (a vision
//! encoder's) become a pyramid.
//!
//! Level and set strides are exact rationals, `num_rational::Ratio<usize>`
//! (re-exported as `bunsen::public::num_rational`): a backbone's are whole,
//! a map finer than a whole stride is at a fraction (`7/2`).
//!
//! The heads are given the input image's size: a map head's stage can
//! resize its map to it, for a map at the input's resolution (stride 1)
//! whatever the levels' sizes.
//!
//! A model whose fusion holds frame attentions (its batch clips of frames,
//! [`try_frames`](DensePredictionMeta::try_frames)) also runs a frame at a
//! time: [`forward_streaming`](DensePredictionModel::forward_streaming)
//! takes the [`DenseFrameCache`]s of the earlier frames it attends to and
//! returns the frame's own.
//!
//! `testing` (behind the `testing` feature) holds `toy_conv`,
//! `toy_dense_structure`, `toy_vision_encoder`,
//! `toy_vision_encoder_dense_structure`, `toy_plain_conv`, `toy_reassemble`,
//! `toy_patch14_vision_encoder`, `toy_reassemble_dense_structure`,
//! `toy_residual_conv_unit`, `toy_dpt_fusion`, `toy_dpt_dense_structure` and
//! `toy_dpt_head`, the toy dense models tests build on, and
//! `dpt_fusion_reference` and `dpt_head_reference`, DPT computed directly in
//! transformers' order.

mod model;
mod streaming;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
mod vision_encoder_backbone;

pub use model::*;
pub use streaming::*;
pub use vision_encoder_backbone::*;
