//! # Image models
//!
//! Whole image models assembled from the blocks, each the one type a family
//! of checkpoints builds: [`conv_net`], the generic residual conv net
//! ([`ConvNetModel`](conv_net::ConvNetModel)), which every residual conv-net
//! family is; and [`dense_prediction`], a backbone, a pyramid fusion and a
//! tower head
//! ([`DensePredictionModel`](dense_prediction::DensePredictionModel)), which
//! a dense detector is. A family's kit holds no model of its own: its policy
//! lowers to the generic one, and its interop maps its checkpoints' names onto
//! the generic model's paths.
//!
//! [`classifier_head`] is the head every image model ends in, the conv net
//! and the vision encoder
//! ([`VisionEncoderModel`](crate::blocks::transformers::models::vision_encoder::VisionEncoderModel))
//! alike: [`ClassifierHead`](classifier_head::ClassifierHead), after the
//! model's own pool.
//!
//! ## Discussion
//!
//! `ResNet` and its kin are [`ConvNetModel`](conv_net::ConvNetModel)s.

pub mod classifier_head;
pub mod conv_net;
pub mod dense_prediction;
