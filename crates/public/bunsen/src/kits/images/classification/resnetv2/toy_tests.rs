//! The toy models against timm's own `ResNetV2`.
//!
//! `testdata/resnetv2/` holds eight tiny seeded timm `ResNetV2`s and their
//! answers, computed in float64 (`tools/gen_resnetv2_toy_fixtures.py`, timm's
//! `timm.models.resnetv2.ResNetV2`), each four stages of one pre-activation
//! unit: a `BiT` (weight-standardized convs, 32-group norms, the `fixed`
//! stem), and the same on odd sizes; batch norms on the plain stem; basic
//! units on a deep stem with average-pool shortcuts; group norms and
//! `EvoNorm-S0` on that stem; and the hybrid `ViT`'s backbone (not
//! pre-activation, every conv and the stem's pool SAME-padded), on even and
//! odd sizes. Each is the [`ResNetV2ContractConfig`] of the
//! same knobs. The weights, under timm's names, load through
//! [`load_resnetv2_tensors`]; each stage output, the pooled features and the
//! logits are checked against timm's.

use burn::{
    nn::BatchNormConfig,
    prelude::*,
};
use serial_test::serial;

use super::{
    BIT_STD_CONV_EPSILON,
    ResNetV2ContractConfig,
    ResNetV2StemKind,
    interop::timm::load_resnetv2_tensors,
};
use crate::{
    blocks::{
        images::models::conv_net::ConvNetModel,
        norm::EvoNormS0Config,
    },
    burner::module::ModuleInit,
    kits::images::{
        classification::driver::ImageClassifier,
        support::encoder::ImageEncoder,
    },
    support::testing::{
        ToyFixture,
        guarded_performance_device,
        testdata,
    },
};

/// Four stages of one unit, `channels` wide on a `stem_chs` stem, 10
/// classes.
fn toy_policy(
    channels: [usize; 4],
    stem_chs: usize,
) -> ResNetV2ContractConfig {
    ResNetV2ContractConfig::new(vec![1; 4], 10)
        .with_channels(channels.to_vec())
        .with_stem_chs(stem_chs)
}

/// `toy_bit`'s knobs.
fn bit() -> ResNetV2ContractConfig {
    toy_policy([128, 128, 256, 256], 32)
        .with_stem_type(ResNetV2StemKind::Fixed)
        .with_std_conv(Some(BIT_STD_CONV_EPSILON))
}

/// The deep stem with average-pool shortcuts, plain convs.
fn deep(
    channels: [usize; 4],
    stem_chs: usize,
) -> ResNetV2ContractConfig {
    toy_policy(channels, stem_chs)
        .with_stem_type(ResNetV2StemKind::Deep)
        .with_avg_down(true)
}

/// The hybrid `ViT`'s backbone's knobs (timm's `_resnetv2`), with a head.
fn hybrid() -> ResNetV2ContractConfig {
    toy_policy([128, 128, 256, 256], 32)
        .with_stem_type(ResNetV2StemKind::Same)
        .with_std_conv(Some(BIT_STD_CONV_EPSILON))
        .with_same_pad(true)
        .with_preact(false)
}

/// Every stage, the pooled features and the logits of the toy `name`,
/// built from `policy`, are timm's.
fn check_toy(
    name: &str,
    policy: ResNetV2ContractConfig,
) {
    let (device, _memory) = guarded_performance_device();
    let path = testdata!("resnetv2").join(format!("{name}.safetensors"));
    let mut fixture = ToyFixture::load(path, &device);
    let mut model: ConvNetModel = policy.init(&device);
    let applied = load_resnetv2_tensors(&mut model, fixture.take_weights()).expect("load the toy");
    assert!(
        applied
            .unused
            .iter()
            .all(|n| n.ends_with(".num_batches_tracked")),
        "{name}: {:?}",
        applied.unused
    );
    let images: Tensor<4> = fixture.io("images");
    let stages = model.forward_intermediates(images.clone());
    assert_eq!(stages.len(), 5, "{name}: the stem and four stages");
    for (k, stage) in stages.into_iter().enumerate() {
        fixture.assert_io(name, &format!("stage_{k}"), stage);
    }
    fixture.assert_io(name, "pooled", model.forward_pooled(images.clone()));
    fixture.assert_io(name, "logits", model.forward_logits(images));
}

/// `BiT`: weight-standardized convs, group norms, the `fixed` stem.
#[test]
#[serial]
fn test_bit_toy_is_timms() {
    check_toy("toy_bit", bit());
}

/// `BiT` on odd sizes: the zero-padded pool's windows past the edge.
#[test]
#[serial]
fn test_bit_odd_toy_is_timms() {
    check_toy("toy_bit_odd", bit());
}

/// Batch norms on the plain stem.
#[test]
#[serial]
fn test_bn_toy_is_timms() {
    check_toy(
        "toy_bn",
        toy_policy([64, 128, 128, 256], 32).with_norm(BatchNormConfig::new(0).into()),
    );
}

/// Basic units on the deep stem, average-pool shortcuts, batch norms.
#[test]
#[serial]
fn test_basic_deep_toy_is_timms() {
    check_toy(
        "toy_basic_deep",
        deep([16, 32, 64, 128], 32)
            .with_basic(true)
            .with_bottle_ratio(1.0)
            .with_norm(BatchNormConfig::new(0).into()),
    );
}

/// Group norms on the deep stem.
#[test]
#[serial]
fn test_gn_deep_toy_is_timms() {
    check_toy("toy_gn_deep", deep([128, 128, 256, 256], 64));
}

/// `EvoNorm-S0` on the deep stem.
#[test]
#[serial]
fn test_evos_toy_is_timms() {
    check_toy(
        "toy_evos",
        deep([128, 128, 256, 256], 64).with_norm(EvoNormS0Config::new(0).into()),
    );
}

/// The hybrid `ViT`'s backbone on 32x32 images: each stride-2 layer's SAME
/// pad is uneven, the odd pixel bottom-right.
#[test]
#[serial]
fn test_hybrid_toy_is_timms() {
    check_toy("toy_hybrid", hybrid());
}

/// The hybrid `ViT`'s backbone on 35x35 images: its SAME pads even.
#[test]
#[serial]
fn test_hybrid_odd_toy_is_timms() {
    check_toy("toy_hybrid_odd", hybrid());
}
