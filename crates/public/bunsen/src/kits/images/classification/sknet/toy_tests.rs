//! The toy models against timm's own `SKNet`.
//!
//! `testdata/sknet/` holds three tiny seeded timm `SKNet`s and their answers,
//! computed in float64 (`validation/tools/gen_sknet_toy_fixtures.py`, timm's
//! `ResNet` of `sknet.py`'s blocks), each on timm's 7x7 stem, its first stage
//! of two blocks: `skresnet18`'s knobs (basic blocks, the selective kernel
//! their first conv, the input split across its paths), on even and odd sizes;
//! and `skresnext50_32x4d`'s (grouped bottlenecks, every path reading the whole
//! input). Each is the [`SKNetContractConfig`] of the same knobs. The weights,
//! under timm's names, load through [`load_sknet_tensors`]; each stage
//! output, the pooled features and the logits are checked against timm's.

use serial_test::serial;

use super::{
    SKNetContractConfig,
    interop::timm::load_sknet_tensors,
};
use crate::{
    kits::images::{
        classification::resnet::{
            BottleneckPolicyConfig,
            ResNetContractConfig,
        },
        support::testing::assert_image_toy,
    },
    support::testing::{
        Leftover,
        guarded_performance_device,
        testdata,
    },
};

/// `skresnet18`'s knobs at `(16, 32, 32, 64)` planes, stages of
/// `[2, 1, 1, 1]` blocks, 10 classes.
fn skresnet() -> SKNetContractConfig {
    SKNetContractConfig::new(
        ResNetContractConfig::new(vec![2, 1, 1, 1], 10).with_channels(vec![16, 32, 32, 64]),
    )
    .with_rd_ratio(0.125)
    .with_rd_divisor(16)
}

/// Every stage, the pooled features and the logits of the toy `name`,
/// built from `policy`, are timm's.
fn check_toy(
    name: &str,
    policy: SKNetContractConfig,
) {
    let (device, _memory) = guarded_performance_device();
    assert_image_toy(
        testdata!("sknet").join(format!("{name}.safetensors")),
        &policy,
        |model, weights| load_sknet_tensors(model, weights),
        Leftover::Suffix(".num_batches_tracked"),
        &device,
    );
}

/// `skresnet18`'s knobs.
#[test]
#[serial]
fn test_skresnet_toy_is_timms() {
    check_toy("toy_skresnet", skresnet());
}

/// `skresnet18`'s knobs on odd sizes.
#[test]
#[serial]
fn test_skresnet_odd_toy_is_timms() {
    check_toy("toy_skresnet_odd", skresnet());
}

/// `skresnext50_32x4d`'s: grouped bottlenecks, every path reading the whole
/// input.
#[test]
#[serial]
fn test_skresnext_toy_is_timms() {
    check_toy(
        "toy_skresnext",
        SKNetContractConfig::new(
            ResNetContractConfig::new(vec![2, 1, 1, 1], 10)
                .with_channels(vec![8, 16, 32, 64])
                .with_bottleneck_policy(Some(
                    BottleneckPolicyConfig::new()
                        .with_base_width(16)
                        .with_cardinality(4),
                )),
        )
        .with_rd_ratio(0.0625)
        .with_rd_divisor(32)
        .with_split_input(false),
    );
}
