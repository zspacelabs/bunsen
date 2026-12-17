//! The toy models against timm's own `XCiT`s.
//!
//! `testdata/xcit/` holds four tiny seeded timm `Xcit`s and their answers,
//! computed in float64 (`validation/tools/gen_xcit_toy_fixtures.py`), each on
//! 32x32 images, 32 wide, two layers of four heads and two class-attention
//! blocks, the batch norms' running statistics seeded: in patches of 16 with
//! the class token's second norm (as timm's nano checkpoints are built); in
//! patches of 8 with every token's (`tokens_norm`); pooled by the patch
//! tokens' mean; and headless. Each is the [`XCiTContractConfig`] of the
//! same knobs. The weights, under timm's names, load through
//! [`load_xcit_tensors`], the batch norms' counters dropped; each layer's map,
//! the output tokens, the pooled features and the logits are checked against
//! timm's.

use serial_test::serial;

use super::{
    XCiTContractConfig,
    interop::timm::load_xcit_tensors,
};
use crate::{
    blocks::transformers::models::vision_encoder::TokenPoolKind,
    kits::images::support::testing::assert_image_toy,
    support::testing::{
        Leftover,
        guarded_performance_device,
        testdata,
    },
};

/// The toys' `XCiT`: 32x32 images in patches of `patch`, 32 wide, two layers
/// of four heads, `classes` classes.
fn toy(
    patch: usize,
    classes: usize,
) -> XCiTContractConfig {
    XCiTContractConfig::new(32, patch, 32, 2, 4, classes)
}

/// Every layer, the output tokens, the pooled features and the logits are
/// timm's.
fn check_toy(
    name: &str,
    policy: XCiTContractConfig,
) {
    let (device, _memory) = guarded_performance_device();
    assert_image_toy(
        testdata!("xcit").join(format!("{name}.safetensors")),
        &policy,
        |model, weights| load_xcit_tensors(model, weights),
        Leftover::Suffix(".num_batches_tracked"),
        &device,
    );
}

/// As timm's nano checkpoints are built: patches of 16, the class token's
/// second norm, the class token's pool.
#[test]
#[serial]
fn test_xcit_toy_is_timms() {
    check_toy("toy_xcit", toy(16, 10));
}

/// Patches of 8, every token's second norm in the class blocks.
#[test]
#[serial]
fn test_p8_tokens_norm_toy_is_timms() {
    check_toy("toy_xcit_p8", toy(8, 10).with_tokens_norm(true));
}

/// Pooled by the patch tokens' mean, after the class-attention tail.
#[test]
#[serial]
fn test_avg_toy_is_timms() {
    check_toy(
        "toy_xcit_avg",
        toy(16, 10).with_global_pool(TokenPoolKind::Avg),
    );
}

/// No classifier: the output is the pooled features.
#[test]
#[serial]
fn test_headless_toy_is_timms() {
    check_toy("toy_xcit_headless", toy(16, 0));
}
