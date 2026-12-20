//! # Image classification
//!
//! Image classifiers: an image in, a score for each class out, after
//! [`timm`](https://github.com/huggingface/pytorch-image-models)'s and
//! torchvision's.
//!
//! The task's model-generic part is [`driver`]: the
//! [`ImageClassifier`](driver::ImageClassifier) seam every classifier
//! implements, and the top classes of its logits. The kits:
//!
//! - [`resnet`]: the `ResNet` family, built as the generic conv net
//!   ([`ConvNetModel`](crate::blocks::images::models::conv_net::ConvNetModel)).
//!   76 architecture classes (`resnet18` to `resnet152`, `resnet50_gn`, the C,
//!   D, S and T variants, the `ResNeXt`s, the wide `ResNet`s, the
//!   squeeze-excite and ECA nets, the anti-aliased nets, and the `ResNet-RS`s),
//!   and 145 pretrained rows, torchvision's and `timm`'s hub repos, loaded by
//!   name through
//!   [`default_resnet_factory`](resnet::pretrained::default_resnet_factory).
//!   Its [compatibility](resnet#compatibility) section lists what of `timm`'s
//!   `ResNet` is missing.
//! - [`vit`]: the Vision Transformer, built as the generic vision encoder
//!   ([`VisionEncoderModel`](crate::blocks::transformers::models::vision_encoder::VisionEncoderModel)).
//!   142 architecture classes, generated from timm's `vision_transformer.py`
//!   and `vision_transformer_hybrid.py` (from `vit_tiny_patch16_224` and the
//!   CLIP image towers to the `SigLIP`, `DINOv2`, sbb, C-RADIO, `AIMv2` and
//!   `BEiT3` archs, and the hybrids on a `ResNetV2`), and 305 pretrained rows,
//!   timm's hub repos, loaded by name through
//!   [`default_vit_factory`](vit::pretrained::default_vit_factory).
//! - [`deit`]: `DeiT` and `DeiT` III, `ViT`s built the same way, the distilled
//!   ones with a distillation token and a second classifier. 16 architecture
//!   classes, loaded from timm's hub repos through
//!   [`default_deit_factory`](deit::pretrained::default_deit_factory).
//! - [`beit`]: `BEiT` and `BEiT` v2, `ViT`s whose attention adds a relative
//!   position bias per layer, built the same way. 7 architecture classes,
//!   loaded from timm's hub repos through
//!   [`default_beit_factory`](beit::pretrained::default_beit_factory).
//! - [`cait`]: `CaiT`, `ViT`s with talking-heads attention whose class token
//!   joins after the transformer, in class-attention layers, built the same
//!   way. 10 architecture classes, loaded from timm's hub repos through
//!   [`default_cait_factory`](cait::pretrained::default_cait_factory).
//! - [`xcit`]: `XCiT`, image transformers whose attention mixes channels rather
//!   than tokens, over a conv stem, their class token joining after the
//!   transformer, built the same way. 28 architecture classes, loaded from
//!   timm's hub repos through
//!   [`default_xcit_factory`](xcit::pretrained::default_xcit_factory).
//! - [`regnet`]: `RegNetX`, `RegNetY`, `RegNetV` and `RegNetZ`, built as the
//!   generic conv net, their widths generated from timm's configs; architecture
//!   classes and timm's hub repos, loaded by name through
//!   [`default_regnet_factory`](regnet::pretrained::default_regnet_factory).
//! - [`res2net`]: `Res2Net` and `Res2NeXt`, `ResNet`s whose bottlenecks mix by
//!   a scale split, built as the generic conv net; architecture classes and
//!   timm's hub repos, loaded by name through
//!   [`default_res2net_factory`](res2net::pretrained::default_res2net_factory).
//! - [`resnest`]: `ResNeSt`, `ResNet`s whose bottlenecks mix by a split
//!   attention, built as the generic conv net; architecture classes and timm's
//!   hub repos, loaded by name through
//!   [`default_resnest_factory`](resnest::pretrained::default_resnest_factory).
//! - [`resnetv2`]: the pre-activation `ResNetV2` and `BiT`, built as the
//!   generic conv net; architecture classes and timm's hub repos, loaded by
//!   name through
//!   [`default_resnetv2_factory`](resnetv2::pretrained::default_resnetv2_factory).
//! - [`sknet`]: Selective Kernel Networks, `ResNet`s whose mixer selects its
//!   kernel, built as the generic conv net; architecture classes and timm's hub
//!   repos, loaded by name through
//!   [`default_sknet_factory`](sknet::pretrained::default_sknet_factory).
//! - [`swin`]: the Swin Transformer, V1 (with the Swin-S3 geometries) and V2,
//!   built as the generic staged vision encoder, with timm's hub repos.
//! - [`yolo`] (preview): Ultralytics' YOLO classifiers, `YOLOv8`'s, `YOLO11`'s
//!   and `YOLO26`'s, built as the generic conv net from a generation's layer
//!   table at a scale; the architecture classes of the released geometries.
//!
//! [`pretrained`] is every kit's pretrained pathway at once: each kit's
//! factory, type-erased, as one table a tool loads any image kit's model
//! through.

pub mod beit;
pub mod cait;
pub mod deit;
pub mod driver;
pub mod pretrained;
pub mod regnet;
pub mod res2net;
pub mod resnest;
pub mod resnet;
pub mod resnetv2;
pub mod sknet;
pub mod swin;
pub mod vit;
pub mod xcit;
pub mod yolo;
