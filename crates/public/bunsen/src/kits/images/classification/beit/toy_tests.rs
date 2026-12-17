//! The toy models against timm's own `BEiT`s.
//!
//! `testdata/beit/` holds three tiny seeded timm `Beit`s and their answers,
//! computed in float64 (`validation/tools/gen_beit_toy_fixtures.py`), each on
//! 16x16 images in 4x4 patches, 16 wide, two layers of two heads, pooled by the
//! patch tokens' mean with layer scale: as timm's checkpoints are built (a
//! relative position bias per layer); with a position embedding instead; and
//! headless. Each is the [`BEiTContractConfig`] of the same knobs. The
//! weights, under timm's names, load through [`load_beit_tensors`]; each
//! layer's map, the output tokens, the pooled features and the logits are
//! checked against timm's.

use serial_test::serial;

use super::{
    BEiTContractConfig,
    interop::timm::load_beit_tensors,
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
/// heads, `classes` classes, pooled by the patch tokens' mean, with layer
/// scale.
fn toy_vit(classes: usize) -> ViTContractConfig {
    ViTContractConfig::new(16, 4, 16, 2, 2, classes)
        .with_global_pool(TokenPoolKind::Avg)
        .with_layer_scale(true)
}

/// Every layer, the output tokens, the pooled features and the logits are
/// timm's.
fn check_toy(
    name: &str,
    policy: BEiTContractConfig,
) {
    let (device, _memory) = guarded_performance_device();
    assert_image_toy(
        testdata!("beit").join(format!("{name}.safetensors")),
        &policy,
        |model, weights| load_beit_tensors(model, weights),
        Leftover::None,
        &device,
    );
}

/// As timm's checkpoints are built: a relative position bias per layer over
/// the grid and the class token, no position embedding.
#[test]
#[serial]
fn test_beit_toy_is_timms() {
    check_toy("toy_beit", BEiTContractConfig::new(toy_vit(10)));
}

/// A learnt position embedding, no relative position bias.
#[test]
#[serial]
fn test_abs_pos_toy_is_timms() {
    check_toy(
        "toy_beit_abs_pos",
        BEiTContractConfig::new(toy_vit(10))
            .with_abs_pos_embed(true)
            .with_rel_pos_bias(false),
    );
}

/// No classifier: the output is the pooled features.
#[test]
#[serial]
fn test_headless_toy_is_timms() {
    check_toy("toy_beit_headless", BEiTContractConfig::new(toy_vit(0)));
}
