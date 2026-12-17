//! The toy models against timm's own `DeiT`s.
//!
//! `testdata/deit/` holds three tiny seeded timm `DeiT`s and their answers,
//! computed in float64 (`validation/tools/gen_deit_toy_fixtures.py`), each on
//! 16x16 images in 4x4 patches, 16 wide, two layers of two heads: timm's
//! `VisionTransformerDistilled`, with its classifiers and without; and
//! `DeiT` III's `VisionTransformer`. Each is the [`DeiTContractConfig`] of the
//! same knobs. The weights, under timm's names, load through the vit kit's
//! [`load_vit_tensors`]; each layer's map, the output tokens, the pooled
//! features and the logits are checked against timm's.

use serial_test::serial;

use super::DeiTContractConfig;
use crate::{
    kits::images::{
        classification::vit::{
            ViTContractConfig,
            interop::timm::load_vit_tensors,
        },
        support::testing::assert_image_toy,
    },
    support::testing::{
        Leftover,
        guarded_performance_device,
        testdata,
    },
};

/// The toys' `ViT`: 16x16 images in 4x4 patches, 16 wide, two layers of two
/// heads, `classes` classes.
fn toy_vit(classes: usize) -> ViTContractConfig {
    ViTContractConfig::new(16, 4, 16, 2, 2, classes)
}

/// Every layer, the output tokens, the pooled features and the logits are
/// timm's.
fn check_toy(
    name: &str,
    policy: DeiTContractConfig,
) {
    let (device, _memory) = guarded_performance_device();
    assert_image_toy(
        testdata!("deit").join(format!("{name}.safetensors")),
        &policy,
        |model, weights| load_vit_tensors(model, weights),
        Leftover::None,
        &device,
    );
}

/// The distillation token and its classifier, averaged with the class
/// token's.
#[test]
#[serial]
fn test_distilled_toy_is_timms() {
    check_toy(
        "toy_distilled",
        DeiTContractConfig::new(toy_vit(10)).with_distilled(true),
    );
}

/// `DeiT` III: the position embedding over the patches alone, layer scale.
#[test]
#[serial]
fn test_deit3_toy_is_timms() {
    check_toy(
        "toy_deit3",
        DeiTContractConfig::new(toy_vit(10).with_no_embed_class(true).with_layer_scale(true)),
    );
}

/// No classifiers: the output is the two tokens' mean.
#[test]
#[serial]
fn test_distilled_headless_toy_is_timms() {
    check_toy(
        "toy_distilled_headless",
        DeiTContractConfig::new(toy_vit(0)).with_distilled(true),
    );
}
