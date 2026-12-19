//! The toy Depth Anything models against `transformers`' own.
//!
//! `testdata/depth_anything/depth_anything_toy.safetensors` is a tiny seeded
//! `transformers` `DepthAnythingForDepthEstimation`'s weights, under the
//! names the Hub's `-hf` checkpoints write, and its answers in float64 on
//! those weights (`validation/tools/gen_depth_anything_toy_fixtures.py`), on a
//! `[2, 3, 42, 70]` batch: a 3x5 patch grid against the 4x4 position table.
//! `depth_anything_toy.config.json` is its `config.json`: a 16-wide `DINOv2` of
//! five layers tapped after layers 1, 2, 4 and 5, reassembled to 4, 6, 8 and
//! 12 channels, fused at 8, a relative head through 6.
//! `depth_anything_metric_toy` is the same model with a metric head (a
//! sigmoid times `max_depth` 20), and its answers.
//!
//! The policy is read from the `config.json`; the weights load through the
//! kit's rekey, every parameter loaded and nothing left over; the backbone's
//! taps, the reassembled levels and the depth are checked against the
//! reference's. The fixture's `exact_*` answers are the same run with its
//! position table resampled in float64, the float64 check's reference.

use alloc::{
    format,
    string::String,
    vec::Vec,
};

use burn::{
    module::Module,
    tensor::{
        DType,
        Tensor,
    },
};
use serial_test::serial;

use super::{
    DepthAnythingContractConfig,
    DepthAnythingOutput,
    interop::transformers::{
        depth_anything_config_from_path,
        load_depth_anything_tensors,
    },
};
use crate::{
    blocks::images::{
        models::dense_prediction::DensePredictionModel,
        patching::pos_embed_resample::PosEmbedResample,
    },
    burner::module::DTypeMapper,
    kits::images::support::testing::DenseToy,
    support::testing::{
        Leftover,
        NamedBound,
        ToyFixture,
        cpu_device,
        guarded_performance_device,
        testdata,
    },
};

/// What the rekey drops: the mask token, which only masked pretraining
/// reads, and the coarsest fusion layer's first unit, which never runs.
const DROPPED: [&str; 5] = [
    "backbone.embeddings.mask_token",
    "neck.fusion_stage.layers.0.residual_layer1.convolution1.bias",
    "neck.fusion_stage.layers.0.residual_layer1.convolution1.weight",
    "neck.fusion_stage.layers.0.residual_layer1.convolution2.bias",
    "neck.fusion_stage.layers.0.residual_layer1.convolution2.weight",
];

/// The relative toy's fixture stem.
const RELATIVE_TOY: &str = "depth_anything_toy";

/// The metric toy's fixture stem.
const METRIC_TOY: &str = "depth_anything_metric_toy";

/// The toy `stem`'s policy, from its `config.json`.
fn toy_policy(stem: &str) -> DepthAnythingContractConfig {
    depth_anything_config_from_path(&testdata!(&format!("depth_anything/{stem}.config.json")))
        .unwrap()
}

/// The largest absolute difference of `actual` from `expected`.
fn worst<const D: usize>(
    actual: Tensor<D>,
    expected: Tensor<D>,
) -> f64 {
    assert_eq!(actual.dims(), expected.dims());
    (actual - expected).abs().max().into_scalar()
}

/// The model's taps, reassembled levels and depth on `images`, each with
/// its name in the fixture.
fn answers(
    model: &DensePredictionModel,
    images: Tensor<4>,
) -> Vec<(String, Tensor<4>)> {
    let mut out = Vec::new();
    for (i, tap) in model.forward_taps(images.clone()).into_iter().enumerate() {
        out.push((format!("tap_{i}"), tap));
    }
    for (i, level) in model
        .forward_reassembled(images.clone())
        .into_iter()
        .enumerate()
    {
        out.push((format!("reassembled_{i}"), level));
    }
    let depth = model.forward(images).remove(0).remove(0);
    out.push(("depth".into(), depth));
    out
}

/// The toy's `config.json` reads as its policy: `DINOv2`'s knobs, the taps
/// one less than `out_indices`, the neck's widths, a relative head; the
/// metric toy's is the same, a metric head of `max_depth` 20.
#[test]
fn test_toy_config() {
    let policy = toy_policy(RELATIVE_TOY);
    let encoder = &policy.encoder;
    assert_eq!(
        (
            encoder.image_size,
            encoder.patch_size,
            encoder.embed_dim,
            encoder.depth,
            encoder.num_heads
        ),
        (56, 14, 16, 5, 2)
    );
    assert_eq!(policy.taps, [0, 1, 3, 4]);
    assert_eq!(policy.neck_hidden_sizes, [4, 6, 8, 12]);
    assert_eq!(policy.reassemble_factors, [4.0, 2.0, 1.0, 0.5]);
    assert_eq!((policy.fusion_hidden_size, policy.head_hidden_size), (8, 6));
    assert_eq!(policy.pos_resample, PosEmbedResample::ToSize);
    assert_eq!(policy.output, DepthAnythingOutput::Relative);
    let metric = toy_policy(METRIC_TOY);
    assert_eq!(
        metric.output,
        DepthAnythingOutput::Metric { max_depth: 20.0 }
    );
    assert_eq!(
        format!("{:?}", metric.with_output(DepthAnythingOutput::Relative)),
        format!("{policy:?}")
    );
}

/// The toy, loaded through the kit's rekey (every parameter loaded, nothing
/// left but [`DROPPED`]), is
/// `transformers`' on its non-square batch: its taps, its reassembled levels
/// and its depth (positive throughout, so every pixel is compared).
///
/// In f32 on the test device, at the toy tolerance: a max abs diff of
/// `1.9e-6` (measured on wgpu). In f64 on the CPU, against the same run with
/// its position table resampled in float64 (`exact_*`; `transformers`
/// resamples it in float32 whatever the model's dtype, which leaves its own
/// answers `1.3e-6` from bunsen's in f64), held to `1e-12`.
#[test]
#[serial]
fn test_toy_is_transformers() {
    check_toy(RELATIVE_TOY);
}

/// The metric toy is `transformers`' as the relative one is: its depth a
/// sigmoid times 20, in metres, on both sides of the sigmoid's midpoint.
///
/// In f32 on the test device, at the toy tolerance: a max abs diff of
/// `4.8e-6`, on depths of up to 20 (measured on wgpu). In f64 on the CPU,
/// held to `1e-12` (measured: `8.9e-15`).
#[test]
#[serial]
fn test_metric_toy_is_transformers() {
    check_toy(METRIC_TOY);
}

/// The toy `stem` against its fixture, in f32 on the test device and in f64
/// on the CPU.
fn check_toy(stem: &str) {
    let (device, _memory) = guarded_performance_device();
    let policy = toy_policy(stem);
    let path = testdata!(&format!("depth_anything/{stem}.safetensors"));
    let toy = DenseToy::load(
        &path,
        &policy,
        |model, tensors| load_depth_anything_tensors(model, &policy, tensors),
        Leftover::Exactly(&DROPPED),
        &device,
    );
    let images = toy.images();
    let mut worst_f32: f64 = 0.0;
    for (name, actual) in answers(&toy.model, images) {
        let expected: Tensor<4> = toy.fixture.io(&name);
        let gap = worst(actual.clone(), expected);
        eprintln!("f32 {name}: off by at most {gap:.2e}");
        worst_f32 = worst_f32.max(gap);
        toy.fixture.assert_io(&toy.name, &name, actual);
    }
    let depth: Tensor<4> = toy.fixture.io("depth");
    let lowest: f64 = depth.min().into_scalar();
    assert!(lowest > 0.0, "a positive map: {lowest:e}");
    eprintln!("f32: off by at most {worst_f32:.2e}");

    let cpu = cpu_device();
    if !cpu.supports_dtype(DType::F64) {
        return;
    }
    let fixture = ToyFixture::load(&path, &cpu);
    let model = toy.model.fork(&cpu).map(&mut DTypeMapper::new(DType::F64));
    let images = fixture.io_as::<4>("images", DType::F64);
    let mut worst_f64: f64 = 0.0;
    for (name, actual) in answers(&model, images) {
        assert_eq!(actual.dtype(), DType::F64, "{name}");
        let gap = worst(
            actual,
            fixture.io_as::<4>(&format!("exact_{name}"), DType::F64),
        );
        eprintln!("f64 {name}: off by at most {gap:.2e}");
        worst_f64 = worst_f64.max(gap);
    }
    NamedBound::new("Depth Anything's f64 toy", 1e-12).assert_holds(
        &format!("the toy Depth Anything model {stem} against transformers'"),
        worst_f64,
        &cpu,
    );
}
