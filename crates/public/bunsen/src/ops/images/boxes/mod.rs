//! # Boxes from dense maps
//!
//! A dense detector predicts at every *grid point* of a feature pyramid: a
//! box tower's raw map and a class tower's per level. The ops here turn them
//! into detections.
//!
//! - **Decode** ([`try_decode_boxes`]): the levels flattened into points,
//!   finest first and each row by row ([`flatten_levels`]); each point at its
//!   cell's centre in input pixels ([`try_grid_points`]); its four distances to
//!   its box's sides (left, top, right, bottom) from the box tower
//!   ([`BoxDistanceEncoding`]: binned, the expectation of a softmax over
//!   `0..bins` cells, [`binned_distances`]; or direct, the tower's values
//!   themselves); and the corners ([`distances_to_boxes`]).
//! - **Select** ([`try_select_boxes`]): on the device, by one of two modes
//!   ([`BoxSelectionMode`]): greedy suppression within each class by `IoU`
//!   ([`pairwise_iou`]) among the best points above a confidence threshold, or
//!   the top-k (point, class) pairs above it; then a cap
//!   ([`BoxSelectionConfig`]). Only the selected [`ScoredBox`]es are read back.
//!
//! ## Discussion
//!
//! - Binned distances are Generalized Focal Loss's distribution ([Li et al.
//!   2020][ref:li2020gfl]); its loss is not needed at inference.
//! - The device suppression's fixed point is greedy NMS's result: the iteration
//!   Cluster-NMS describes ([Zheng et al. 2022][ref:zheng2022cluster]).
//!
//! ## Architecture
#![doc = architecture_doc!("dense_heads/summary")]
//!
//! See [Dense Heads][mp:dense_heads] for the rest: grid points and the
//! decode, distribution box regression, greedy suppression and why its
//! device form's fixed point is the greedy result, and the top-k of a
//! one-to-one head.
//!
//! [mp:dense_heads]: https://zspacelabs.ai/bunsen/book/modelopedia/d-heads.html
//! [ref:li2020gfl]: https://arxiv.org/abs/2006.04388
//! [ref:zheng2022cluster]: https://arxiv.org/abs/2005.03572

mod decode;
mod select;

pub use decode::*;
pub use select::*;
