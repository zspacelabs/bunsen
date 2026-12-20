//! # Decision models
//!
//! Models that answer typed questions about a state with probabilities over
//! each question's options, in one forward pass, and generate no text. Their
//! encoders are [`encoders`](super::encoders)'.
//!
//! - [`laya`]: Laya (`convaiinnovations/laya`), a `ModernBERT` encoder and a
//!   decision head.
//! - [`pretrained`]: the decision kits' table,
//!   [`decision_kit_factories`](pretrained::decision_kit_factories) (feature
//!   `store`).

pub mod laya;
pub mod pretrained;
