//! The toy models against timm's own `CaiT`s.
//!
//! `testdata/cait/` holds three tiny seeded timm `Cait`s and their answers,
//! computed in float64 (`validation/tools/gen_cait_toy_fixtures.py`), each on
//! 16x16 images in 4x4 patches, 16 wide, two layers of two heads and two
//! class-attention blocks, with layer scale: as timm's checkpoints are built
//! (the class token's pool); pooled by the patch tokens' mean; and headless.
//! Each is the [`CaiTContractConfig`] of the same knobs. The weights, under
//! timm's names, load through [`load_cait_tensors`]; each layer's map, the
//! output tokens, the pooled features and the logits are checked against
//! timm's.

use serial_test::serial;

use super::{
    CaiTContractConfig,
    interop::timm::load_cait_tensors,
};
use crate::{
    blocks::transformers::models::vision_encoder::TokenPoolKind,
    kits::images::{
        classification::vit::ViTContractConfig,
        support::testing::assert_image_toy,
    },
    support::testing::{
        Leftover,
        guarded_performance_device,
        testdata,
    },
};

/// The toys' `ViT`: 16x16 images in 4x4 patches, 16 wide, two layers of two
/// heads, `classes` classes, with layer scale and no pool's norm.
fn toy_vit(classes: usize) -> ViTContractConfig {
    ViTContractConfig::new(16, 4, 16, 2, 2, classes)
        .with_layer_scale(true)
        .with_fc_norm(Some(false))
}

/// Every layer, the output tokens, the pooled features and the logits are
/// timm's.
fn check_toy(
    name: &str,
    policy: CaiTContractConfig,
) {
    let (device, _memory) = guarded_performance_device();
    assert_image_toy(
        testdata!("cait").join(format!("{name}.safetensors")),
        &policy,
        |model, weights| load_cait_tensors(model, weights),
        Leftover::None,
        &device,
    );
}

/// As timm's checkpoints are built: the class token's pool.
#[test]
#[serial]
fn test_cait_toy_is_timms() {
    check_toy("toy_cait", CaiTContractConfig::new(toy_vit(10)));
}

/// Pooled by the patch tokens' mean, after the class-attention tail.
#[test]
#[serial]
fn test_avg_toy_is_timms() {
    check_toy(
        "toy_cait_avg",
        CaiTContractConfig::new(toy_vit(10).with_global_pool(TokenPoolKind::Avg)),
    );
}

/// No classifier: the output is the pooled features.
#[test]
#[serial]
fn test_headless_toy_is_timms() {
    check_toy("toy_cait_headless", CaiTContractConfig::new(toy_vit(0)));
}
