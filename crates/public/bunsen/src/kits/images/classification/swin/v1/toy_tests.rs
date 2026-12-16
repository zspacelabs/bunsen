//! The toy models against timm's own `SwinTransformer`.
//!
//! `testdata/swin/` holds five tiny seeded timm `SwinTransformer`s and their
//! answers, computed in float64
//! (`validation/tools/gen_swin_v1_toy_fixtures.py`), each in 4x4 patches, 16
//! wide, two stages of two blocks (2 and 4 heads), 10 classes: 32x32 images in
//! 4x4 windows; 28x28 images, whose 7x7 grid pads to whole windows and whose
//! odd side the merge pads; a window per stage, 4x4 then 2x2; no `qkv` bias;
//! and no classifier. Each is the [`SwinV1ContractConfig`] of the same knobs.
//! The weights, under timm's names, load through [`load_swin_tensors`]; each
//! stage's map, the output tokens, the pooled features and the logits are
//! checked against timm's.

use serial_test::serial;

use super::SwinV1ContractConfig;
use crate::{
    kits::images::{
        classification::swin::interop::timm::load_swin_tensors,
        support::testing::assert_image_toy,
    },
    support::testing::{
        Leftover,
        guarded_performance_device,
        testdata,
    },
};

/// The toys' geometry: 32x32 images in 4x4 patches, 16 wide, two stages of
/// two blocks (2 and 4 heads), 4x4 windows, 10 classes.
fn toy_policy() -> SwinV1ContractConfig {
    SwinV1ContractConfig::new(32, 16, vec![2, 2], vec![2, 4], 4, 10)
}
/// Each stage's map, the output tokens, the pooled features and the logits
/// of the toy `name` of `policy` are timm's.
fn check_toy(
    name: &str,
    policy: SwinV1ContractConfig,
) {
    let (device, _memory) = guarded_performance_device();
    assert_image_toy(
        testdata!("swin").join(format!("{name}.safetensors")),
        &policy,
        |model, weights| load_swin_tensors(model, weights),
        Leftover::None,
        &device,
    );
}

/// The plain Swin V1 toy is timm's.
#[test]
#[serial]
fn test_v1_toy_is_timms() {
    check_toy("toy_v1", toy_policy());
}

/// 28x28 images: a 7x7 grid padded to whole windows, merged from an odd
/// side.
#[test]
#[serial]
fn test_padded_toy_is_timms() {
    check_toy(
        "toy_v1_pad",
        SwinV1ContractConfig {
            image_size: 28,
            ..toy_policy()
        },
    );
}

/// A window per stage: 4x4, then 2x2.
#[test]
#[serial]
fn test_stage_windows_toy_is_timms() {
    check_toy(
        "toy_v1_stage_windows",
        toy_policy().with_stage_window_sizes(vec![4, 2]),
    );
}

/// The toy without query, key and value biases is timm's.
#[test]
#[serial]
fn test_no_qkv_bias_toy_is_timms() {
    check_toy("toy_v1_no_qkv_bias", toy_policy().with_qkv_bias(false));
}

/// No classifier: the output is the pooled features.
#[test]
#[serial]
fn test_headless_toy_is_timms() {
    check_toy(
        "toy_v1_headless",
        SwinV1ContractConfig {
            num_classes: 0,
            ..toy_policy()
        },
    );
}
