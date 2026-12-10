//! # Image tensor operations
//!
//! The tensor half of an image model's preprocessing, on a
//! `[batch, channels, height, width]` batch of pixel values: cropping and
//! padding to a size ([`center_crop`], [`center_crop_or_pad`]) and
//! per-channel normalisation ([`normalize`]), as torchvision computes them.
//! Decoding and resizing an image file need the `image` crate, and live in
//! `support::images` (feature `images`); the size arithmetic of a model's
//! eval transform is
//! [`ImageEvalTransformConfig`](crate::kits::images::support::transform::ImageEvalTransformConfig)'s.
//!
//! [`boxes`] turns a dense detector's per-level maps into detections:
//! grid points, distances to boxes, and selection by suppression on the
//! device.
//!
//! [`source_maps`] brings a dense model's maps over its input back onto the
//! source image: resized to the input, cut to the image's content, resized to
//! the source, with half-pixel centres or aligned corners. [`class_maps`]
//! turns a semantic segmenter's logits into a class per source pixel that
//! way, arg-maxed; a depth model's map is one such map.
//!
//! [`masks`] turns a segmenting detector's mask coefficients and prototypes
//! into each detection's instance mask, cut to its box.
//!
//! [`windows`] holds what a windowed vision transformer (Swin) does around
//! its attention: partitioning a token grid into windows and back, the
//! stage's window and shift, its cyclic roll, the shifted-window mask, the
//! relative position index and Swin V2's log-spaced coordinate table, and the
//! `2x2` patch merge's collation.

pub mod boxes;
pub mod class_maps;
mod crop;
pub mod masks;
mod normalize;
pub mod source_maps;
pub mod windows;

pub use crop::*;
pub use normalize::*;
