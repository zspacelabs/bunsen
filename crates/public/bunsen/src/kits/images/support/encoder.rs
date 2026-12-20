//! The image-encoder seams: what every image model answers, whatever its
//! tree, and what a model with a global pool adds.

use alloc::vec::Vec;
use core::fmt::Debug;

use burn::Tensor;

use crate::blocks::{
    images::models::{
        conv_net::{
            ConvNetMeta,
            ConvNetModel,
        },
        dense_prediction::{
            DensePredictionMeta,
            DensePredictionModel,
        },
    },
    transformers::models::{
        staged_vision_encoder::{
            StagedVisionEncoderMeta,
            StagedVisionEncoderModel,
        },
        vision_encoder::{
            VisionEncoderMeta,
            VisionEncoderModel,
        },
    },
};

/// An image encoder's unpooled output: a conv net's feature map, or a
/// transformer's tokens.
#[derive(Debug, Clone)]
pub enum ImageFeatures {
    /// A `[batch, channels, height, width]` feature map.
    Spatial(Tensor<4>),

    /// A transformer's tokens, `[batch, prefix + grid_h*grid_w, d]`: the
    /// `prefix` tokens (class, distillation, register) first, then the patch
    /// grid, row by row.
    Tokens {
        /// The `[batch, prefix + grid_h*grid_w, d]` tokens.
        tokens: Tensor<3>,
        /// How many of the tokens precede the patch grid.
        prefix: usize,
        /// The patch grid's `[grid_h, grid_w]`.
        grid: [usize; 2],
    },
}

/// An image model's encoder: images in, features out, before any head.
/// Every image model is one: a model with a global pool is an
/// [`ImagePooledEncoder`] too (a classifier, an
/// [`ImageClassifier`](crate::kits::images::classification::driver::ImageClassifier),
/// is one), and a dense predictor an
/// [`ImageDensePredictor`](super::dense::ImageDensePredictor).
///
/// The trait is object-safe, so a tool holds a `Box<dyn ImageEncoder>` from
/// any kit. Its methods take the eval transform's output
/// ([`ImageEvalTransformConfig`](super::transform::ImageEvalTransformConfig)):
/// normalised `[batch, channels, height, width]` images.
pub trait ImageEncoder: Debug + Send + Sync {
    /// The channel count the model takes.
    fn input_channels(&self) -> usize;

    /// The unpooled features of a `[batch, channels, height, width]` batch:
    /// timm's `forward_features`, the backbone's output.
    fn forward_features(
        &self,
        images: Tensor<4>,
    ) -> ImageFeatures;

    /// Every stage's output, as `[batch, channels_i, height_i, width_i]`
    /// maps, in timm's `feature_info` order (timm's `forward_intermediates`):
    /// what a validation compares stage by stage, and a backbone's taps.
    fn forward_intermediates(
        &self,
        images: Tensor<4>,
    ) -> Vec<Tensor<4>>;
}

/// An image encoder with a global pool: one feature vector per image, what
/// a classifier's head reads and what an embedding is.
///
/// Object-safe, as [`ImageEncoder`] is.
pub trait ImagePooledEncoder: ImageEncoder {
    /// The width of [`forward_pooled`](Self::forward_pooled)'s features:
    /// timm's `num_features`, times its pool's `feat_mult` (2 for
    /// `catavgmax`).
    fn d_features(&self) -> usize;

    /// The pooled `[batch, d_features]` features, the classifier's input
    /// (timm's `forward_head(..., pre_logits=True)`).
    fn forward_pooled(
        &self,
        images: Tensor<4>,
    ) -> Tensor<2>;
}

/// The generic conv net as an image encoder: its unpooled features are the
/// last stage's map, and its stages are timm's `feature_info` for a conv
/// net, the stem's convs (stride 2 on a `ResNet`) and then each stage.
impl ImageEncoder for ConvNetModel {
    fn input_channels(&self) -> usize {
        self.in_channels()
    }

    fn forward_features(
        &self,
        images: Tensor<4>,
    ) -> ImageFeatures {
        ImageFeatures::Spatial(self.feature_map(images))
    }

    fn forward_intermediates(
        &self,
        images: Tensor<4>,
    ) -> Vec<Tensor<4>> {
        self.stage_maps(images)
    }
}

/// The conv net's pool over its pre-pool map, its classifier's input.
impl ImagePooledEncoder for ConvNetModel {
    /// The head's pooled width: the last stage's channels, twice them for a
    /// `catavgmax` pool.
    fn d_features(&self) -> usize {
        self.head.d_features
    }

    fn forward_pooled(
        &self,
        images: Tensor<4>,
    ) -> Tensor<2> {
        self.pooled_features(images)
    }
}

/// The generic vision encoder as an image encoder: its unpooled features are
/// the transformer's output tokens, and its stages are its layers, each
/// output's patch tokens as a map (timm's `forward_intermediates` for a
/// `ViT`).
impl ImageEncoder for VisionEncoderModel {
    fn input_channels(&self) -> usize {
        self.in_channels()
    }

    fn forward_features(
        &self,
        images: Tensor<4>,
    ) -> ImageFeatures {
        let [_, _, height, width] = images.dims();
        let grid = self.input_grid([height, width]);
        ImageFeatures::Tokens {
            tokens: self.feature_tokens(images),
            prefix: self.n_prefix(),
            grid,
        }
    }

    fn forward_intermediates(
        &self,
        images: Tensor<4>,
    ) -> Vec<Tensor<4>> {
        self.layer_maps(images)
    }
}

/// The vision encoder's pool over its tokens.
impl ImagePooledEncoder for VisionEncoderModel {
    /// The token width: every pool reduces to one token.
    fn d_features(&self) -> usize {
        self.d_model()
    }

    fn forward_pooled(
        &self,
        images: Tensor<4>,
    ) -> Tensor<2> {
        self.pooled_features(images)
    }
}

/// The generic staged vision encoder as an image encoder: its unpooled
/// features are the last stage's tokens, no prefix, over the last grid; its
/// stages are timm's `feature_info` for a Swin, each stage's output as a map.
impl ImageEncoder for StagedVisionEncoderModel {
    fn input_channels(&self) -> usize {
        self.in_channels()
    }

    fn forward_features(
        &self,
        images: Tensor<4>,
    ) -> ImageFeatures {
        ImageFeatures::Tokens {
            tokens: self.feature_tokens(images),
            prefix: 0,
            grid: self.stage_grids().last().copied().unwrap_or([0, 0]),
        }
    }

    fn forward_intermediates(
        &self,
        images: Tensor<4>,
    ) -> Vec<Tensor<4>> {
        self.stage_maps(images)
    }
}

/// The staged vision encoder's pool over its last stage's tokens.
impl ImagePooledEncoder for StagedVisionEncoderModel {
    /// The last stage's width.
    fn d_features(&self) -> usize {
        StagedVisionEncoderMeta::d_features(self)
    }

    fn forward_pooled(
        &self,
        images: Tensor<4>,
    ) -> Tensor<2> {
        self.pooled_features(images)
    }
}

/// The generic dense model as an image encoder: its backbone's. Its
/// unpooled features are the backbone's last feature map (a conv net's last
/// stage map, a vision encoder's last layer map), and its stages the
/// backbone's feature maps. It has no global pool.
impl ImageEncoder for DensePredictionModel {
    fn input_channels(&self) -> usize {
        DensePredictionMeta::in_channels(self)
    }

    fn forward_features(
        &self,
        images: Tensor<4>,
    ) -> ImageFeatures {
        ImageFeatures::Spatial(
            self.backbone
                .feature_maps_of(images)
                .pop()
                .expect("a stem map or a layer map at least"),
        )
    }

    fn forward_intermediates(
        &self,
        images: Tensor<4>,
    ) -> Vec<Tensor<4>> {
        self.backbone.feature_maps_of(images)
    }
}
