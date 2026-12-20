//! The toy models against timm's own `Res2Net`.
//!
//! `testdata/res2net/` holds four tiny seeded timm `Res2Net`s and their
//! answers, computed in float64
//! (`validation/tools/gen_res2net_toy_fixtures.py`, timm's `ResNet` of
//! `Bottle2neck`s) at `(8, 16, 32, 64)` planes, some stages of two blocks so
//! the hierarchical branches run: `res2net50_26w_4s`'s knobs; `Res2NeXt`'s
//! grouped branches at three chunks; `res2net50d`'s deep stem and average-pool
//! shortcuts at two chunks, on odd sizes; and eight chunks. Each is the
//! [`Res2NetContractConfig`] of the same knobs. The weights, under timm's
//! names, load through [`load_res2net_tensors`]; each stage output, the pooled
//! features and the logits are checked against timm's.

use serial_test::serial;

use super::{
    Res2NetContractConfig,
    interop::timm::load_res2net_tensors,
};
use crate::{
    kits::images::{
        classification::resnet::{
            BottleneckPolicyConfig,
            ResNetContractConfig,
            ResNetStemKind,
        },
        support::testing::assert_image_toy,
    },
    support::testing::{
        Leftover,
        guarded_performance_device,
        testdata,
    },
};

/// A toy `Res2Net`: stages of `layers` blocks at `(8, 16, 32, 64)` planes,
/// `base_width` per chunk per 64 planes in `cardinality` groups, `scale`
/// chunks, 10 classes.
fn toy_policy(
    layers: [usize; 4],
    base_width: usize,
    cardinality: usize,
    scale: usize,
) -> Res2NetContractConfig {
    Res2NetContractConfig::new(
        ResNetContractConfig::new(layers.to_vec(), 10)
            .with_channels(vec![8, 16, 32, 64])
            .with_bottleneck_policy(Some(
                BottleneckPolicyConfig::new()
                    .with_base_width(base_width)
                    .with_cardinality(cardinality),
            )),
    )
    .with_scale(scale)
}

/// Every stage, the pooled features and the logits of the toy `name`,
/// built from `policy`, are timm's.
fn check_toy(
    name: &str,
    policy: Res2NetContractConfig,
) {
    let (device, _memory) = guarded_performance_device();
    assert_image_toy(
        testdata!("res2net").join(format!("{name}.safetensors")),
        &policy,
        |model, weights| load_res2net_tensors(model, weights),
        Leftover::Suffix(".num_batches_tracked"),
        &device,
    );
}

/// `res2net50_26w_4s`'s knobs.
#[test]
#[serial]
fn test_res2net_toy_is_timms() {
    check_toy("toy_res2net", toy_policy([2, 2, 1, 1], 26, 1, 4));
}

/// `Res2NeXt`'s grouped branches, three chunks.
#[test]
#[serial]
fn test_res2next_toy_is_timms() {
    check_toy("toy_res2next", toy_policy([2, 1, 1, 1], 8, 2, 3));
}

/// `res2net50d`'s deep stem and average-pool shortcuts, two chunks, on odd
/// sizes.
#[test]
#[serial]
fn test_res2net_d_toy_is_timms() {
    let mut policy = toy_policy([1, 2, 1, 1], 48, 1, 2);
    policy.resnet = policy
        .resnet
        .with_stem_type(ResNetStemKind::Deep)
        .with_stem_width(16)
        .with_avg_down(true);
    check_toy("toy_res2net_d", policy);
}

/// Eight chunks.
#[test]
#[serial]
fn test_res2net_8s_toy_is_timms() {
    check_toy("toy_res2net_8s", toy_policy([2, 1, 1, 1], 14, 1, 8));
}
