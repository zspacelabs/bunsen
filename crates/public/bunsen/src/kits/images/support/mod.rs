//! # Shared parts of the image kits
//!
//! What the image kits share across their tasks, at the area's lowest
//! covering level (the [kits layout](crate::kits)):
//!
//! - [`timm`]: the image kits' shared timm tier: its
//!   [`interop`](timm::interop), a timm hub repo's `config.json` and the eval
//!   transform it states.
//! - [`ultralytics`]: the image kits' shared Ultralytics tier: its
//!   [`interop`](ultralytics::interop), a release file's pickled module and the
//!   names its layer table gives each tensor; and the YOLO kits' shared
//!   pretrained pathway over the format.
//! - [`vit`]: the `ViT` policy, [`ViTContractConfig`](vit::ViTContractConfig),
//!   which the `ViT` classifiers and the dense predictors on a `ViT` encoder
//!   build; and [`resnetv2`], the `ResNetV2` policy,
//!   [`ResNetV2ContractConfig`](resnetv2::ResNetV2ContractConfig), the
//!   `ResNetV2` classifiers' and the hybrid `ViT`'s backbone.
//! - [`yolo`]: the YOLO model structure the YOLO kits build:
//!   [`YoloGeneration`](yolo::YoloGeneration) and
//!   [`YoloScaleConfig`](yolo::YoloScaleConfig), the layer tables' blocks, and
//!   the dense models' shared body.
//! - [`transform`]: an image model's eval transform,
//!   [`ImageEvalTransformConfig`](transform::ImageEvalTransformConfig), with
//!   timm's settings and size arithmetic, and the tensor half that crops and
//!   normalises.
//! - [`encoder`]: the seam every image model implements,
//!   [`ImageEncoder`](encoder::ImageEncoder) (features and stage outputs,
//!   whatever the model's tree), and the one a model with a global pool adds,
//!   [`ImagePooledEncoder`](encoder::ImagePooledEncoder) (pooled features).
//! - [`dense`]: the seam a dense predictor adds,
//!   [`ImageDensePredictor`](dense::ImageDensePredictor): named sets of raw
//!   maps per pyramid level ([`DenseMaps`](dense::DenseMaps)).
//! - [`card`]: what a pretrained image model comes with,
//!   [`ImageModelCard`](card::ImageModelCard) (its eval transform and labels),
//!   and the construct every image kit loads,
//!   [`ImageModelConstruct`](card::ImageModelConstruct).
//! - [`source_map`]: a map over an image's pixels, one value per pixel,
//!   [`SourceMap`](source_map::SourceMap): the dense drivers' depth maps, class
//!   maps and instance masks.
//! - `rendering` (feature `images`): a source map's pixels as an image: a float
//!   map's levels and colour ramp, an index map's levels and palette, a set of
//!   pixels, and a rendering blended over its image.
//! - [`imagenet`]: `ImageNet`'s data by its catalog names: the label sets, and
//!   the validation images, pulled from a gated Hub mirror and never shipped.
//! - [`labels`]: a classifier's class labels,
//!   [`ImageLabelSet`](labels::ImageLabelSet) (`ImageNet`'s `WordNet` synsets
//!   and their lemmas, as timm ships them), and the `ImageNet` subset a class
//!   count means.
//! - `eval` (feature `images`): the half of the transform that needs the
//!   `image` crate, from an image file to a model's input.
//! - `frames` (feature `images`): a video's frames, one at a time, the seam a
//!   video driver reads (`ImageFrameSource`): image files from a list or a
//!   directory, or an in-memory pixel tensor; each frame through the eval
//!   transform.

pub mod card;
pub mod dense;
pub mod encoder;
#[cfg(feature = "images")]
pub mod eval;
#[cfg(feature = "images")]
pub mod frames;
pub mod imagenet;
pub mod labels;
#[cfg(feature = "store")]
pub mod pretrained;
#[cfg(feature = "images")]
pub mod rendering;
pub mod resnetv2;
pub mod source_map;
#[cfg(feature = "testing")]
pub mod testing;
pub mod timm;
pub mod transform;
pub mod ultralytics;
pub mod vit;
pub mod yolo;
