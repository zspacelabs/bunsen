//! # Boxes from dense maps
//!
//! A dense detector predicts at every *grid point* of a feature pyramid: a
//! box tower's raw map and a class tower's per level. The ops here turn them
//! into detections.
//!
//! - **Decode** ([`decode_boxes`]): the levels flattened into points, finest
//!   first and each row by row ([`flatten_levels`]); each point at its cell's
//!   centre in input pixels ([`grid_points`]); its four distances to its box's
//!   sides (left, top, right, bottom) from the box tower
//!   ([`BoxDistanceEncoding`]: binned, the expectation of a softmax over
//!   `0..bins` cells, [`binned_distances`]); and the corners
//!   ([`distances_to_boxes`]).
//! - **Select** ([`select_boxes`]): on the device, the best points above a
//!   confidence threshold, greedy suppression within each class by `IoU`
//!   ([`pairwise_iou`]), and a cap ([`BoxSelectionConfig`]); only the selected
//!   [`ScoredBox`]es are read back.
//!
//! ## Discussion
//!
//! - Binned distances are Generalized Focal Loss's distribution ([arXiv:2006.04388](https://arxiv.org/abs/2006.04388));
//!   its loss is not needed at inference.
//! - The device suppression's fixed point is greedy NMS's result: the iteration
//!   Cluster-NMS describes ([arXiv:2005.03572](https://arxiv.org/abs/2005.03572)).

mod decode;
mod select;

pub use decode::*;
pub use select::*;
