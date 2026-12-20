//! The toy Video Depth Anything model against upstream's own.
//!
//! `testdata/depth_anything/video_depth_anything_toy.pth` is a tiny seeded
//! upstream `VideoDepthAnything`'s state dict, as `torch.save` writes
//! upstream's checkpoints, and `video_depth_anything_toy.safetensors` its
//! answers in float64 on those weights
//! (`validation/tools/gen_video_depth_anything_toy_fixtures.py`), on 2 clips
//! of 3 frames, `[6, 3, 28, 42]`: a 2x3 patch grid against the 2x2 position
//! table. The model is a 16-wide `DINOv2` of five layers tapped after layers
//! 0, 1, 3 and 4, reassembled to 8, 16, 32 and 32 channels, fused at 32,
//! with Video Depth Anything's four frame attentions over a 3-frame window.
//!
//! The weights load from the `.pth` through the kit's interop, every
//! parameter loaded and nothing left but what the rekey drops; the
//! backbone's taps, the reassembled levels and the depth are checked
//! against the reference's, whole and in chunks of frames. The fixture's
//! `exact_*` answers are the same run with its position table resampled,
//! and the frame attentions' tables computed, in float64: the float64
//! check's reference.

use alloc::{
    format,
    string::{
        String,
        ToString,
    },
    vec,
    vec::Vec,
};

use burn::{
    module::Module,
    store::{
        bridge,
        burn_pack::Tensor as PackTensor,
    },
    tensor::{
        DType,
        Device,
        Tensor,
        TensorData,
    },
};
use serial_test::serial;

use super::{
    DepthAnythingContractConfig,
    DepthAnythingTemporalConfig,
    interop::video_depth_anything::{
        check_video_depth_anything_tables,
        load_video_depth_anything_tensors,
        video_depth_anything_row_splits,
    },
};
use crate::{
    blocks::{
        images::{
            models::dense_prediction::{
                DensePredictionMeta,
                DensePredictionModel,
            },
            patching::pos_embed_resample::PosEmbedResample,
        },
        maps::MapSeq2dMeta,
    },
    burner::module::{
        DTypeMapper,
        ModuleInit,
        ToStructureConfig,
        module_param_shapes,
    },
    data::formats::{
        read_pytorch_tensors,
        split_rows,
    },
    errors::testing::ErrorMatcher,
    kits::images::support::vit::ViTContractConfig,
    support::testing::{
        NamedBound,
        TestBackend,
        ToyFixture,
        cpu_device,
        guarded_performance_device,
        testdata,
    },
};

/// The toy's fixture stem.
const TOY: &str = "video_depth_anything_toy";

/// The toy's frames per clip.
const FRAMES: usize = 3;

/// What the rekey drops, sorted: the mask token, the coarsest refine
/// block's never-run first unit, and the frame attentions' position tables.
fn dropped() -> Vec<String> {
    let mut names: Vec<String> = [
        "pretrained.mask_token",
        "head.scratch.refinenet4.resConfUnit1.conv1.bias",
        "head.scratch.refinenet4.resConfUnit1.conv1.weight",
        "head.scratch.refinenet4.resConfUnit1.conv2.bias",
        "head.scratch.refinenet4.resConfUnit1.conv2.weight",
    ]
    .map(String::from)
    .to_vec();
    for m in 0..4 {
        for a in 0..2 {
            names.push(format!(
                "head.motion_modules.{m}.temporal_transformer.transformer_blocks.0.\
                 attention_blocks.{a}.pos_encoder.pe"
            ));
        }
    }
    names.sort();
    names
}

/// The toy's policy: a `DINOv2` of 28x28 images in 14x14 patches, 16 wide,
/// five layers of two heads, layer scale, its table resampled by upstream
/// `DINOv2`'s scale and offset; tapped at 0, 1, 3 and 4, reassembled to 8,
/// 16, 32 and 32, fused at 32; temporal over 3 frames.
fn toy_policy() -> DepthAnythingContractConfig {
    DepthAnythingContractConfig::new(
        ViTContractConfig::new(28, 14, 16, 5, 2, 0).with_layer_scale(true),
        vec![0, 1, 3, 4],
        vec![8, 16, 32, 32],
        32,
    )
    .with_pos_resample(PosEmbedResample::ScaleOffset { offset: 0.1 })
    .with_temporal(Some(DepthAnythingTemporalConfig::new().with_frames(FRAMES)))
}

/// The toy's `.pth` state dict, as the checkpoint reader reads it.
fn toy_tensors() -> Vec<PackTensor> {
    read_pytorch_tensors(&testdata!(&format!("depth_anything/{TOY}.pth")))
        .expect("read the toy's .pth")
}

/// The toy model on `device`, loaded from its `.pth` through the kit's
/// interop, and its fixture: every parameter loaded, and nothing left but
/// [`dropped`].
fn load_toy(device: &Device) -> (DensePredictionModel, ToyFixture) {
    let policy = toy_policy();
    let mut model: DensePredictionModel = policy.init(device);
    let loaded = load_video_depth_anything_tensors(&mut model, &policy, toy_tensors())
        .expect("load the toy");
    let mut expected: Vec<String> = module_param_shapes(&model)
        .into_iter()
        .map(|p| p.path)
        .collect();
    let mut applied = loaded.applied;
    expected.sort();
    applied.sort();
    assert_eq!(applied, expected, "every parameter loads");
    let mut unused = loaded.unused;
    unused.sort();
    assert_eq!(
        unused,
        dropped(),
        "the load leaves only what the rekey drops"
    );
    let fixture = ToyFixture::load(
        testdata!(&format!("depth_anything/{TOY}.safetensors")),
        device,
    );
    (model, fixture)
}

/// The largest absolute difference of `actual` from `expected`.
fn worst<const D: usize>(
    actual: Tensor<D>,
    expected: Tensor<D>,
) -> f64 {
    assert_eq!(actual.dims(), expected.dims());
    (actual - expected).abs().max().into_scalar()
}

/// The model's taps, reassembled levels and depth on `images` (the depth in
/// chunks of `chunk` images when one is given), each with its name in the
/// fixture.
fn answers(
    model: &DensePredictionModel,
    images: Tensor<4>,
    chunk: Option<usize>,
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
    let maps = match chunk {
        None => model.forward(images),
        Some(chunk) => model.forward_chunked(images, chunk),
    };
    out.push(("depth".to_string(), maps[0][0].clone()));
    out
}

/// The f32 bound against upstream, on depths of 2.7 to 19.5: measured
/// `5.0e-5` on wgpu (the taps and levels within `3.5e-6`), and `6.5e-2` on
/// CUDA (the taps and levels within `3.6e-3`), whose f32 matmuls run in TF32.
const F32_BOUND: NamedBound =
    NamedBound::new("Video Depth Anything's f32 toy", 2e-4).on_backend(TestBackend::Cuda, 2e-1);

/// The f64 bound against upstream (measured: `7.1e-14`, on depths up to
/// 19.5).
const F64_BOUND: NamedBound = NamedBound::new("Video Depth Anything's f64 toy", 1e-12);

/// The policy's model mixes clips of 3 frames; its frame attentions sit
/// first in the two coarsest laterals and in the carry of the fusion's
/// first two steps.
#[test]
fn test_toy_frames() {
    let structure = toy_policy().try_to_structure().unwrap();
    assert_eq!(structure.try_frames().unwrap(), Some(FRAMES));
    let windows: Vec<Vec<usize>> = structure
        .fusion
        .laterals
        .iter()
        .map(|l| l.frame_windows())
        .collect();
    assert_eq!(windows, [vec![], vec![], vec![FRAMES], vec![FRAMES]]);
}

/// The toy's eight position tables are the ones its frame attentions
/// compute; a table moved by `1e-3`, or one of another window than the
/// policy's, is malformed, naming it.
#[test]
fn test_toy_tables() {
    let tensors = split_rows(toy_tensors(), &video_depth_anything_row_splits()).unwrap();
    assert_eq!(
        check_video_depth_anything_tables(&toy_policy(), &tensors).unwrap(),
        8
    );
    let at = tensors
        .iter()
        .position(|t| t.name.ends_with(".pos_encoder.pe"))
        .unwrap();
    let name = tensors[at].name.clone();
    let table = bridge::to_data(&tensors[at]).unwrap();
    let with_table = |data: TensorData| {
        let mut changed = tensors.clone();
        changed[at] = bridge::from_data(data, name.clone(), None);
        changed
    };
    let mut moved: Vec<f32> = table.try_to_vec().unwrap();
    moved[1] += 1e-3;
    let moved = with_table(TensorData::new(moved, table.shape().clone()));
    ErrorMatcher::malformed()
        .message_contains(&name)
        .assert_err(&check_video_depth_anything_tables(&toy_policy(), &moved));
    let wider = toy_policy().with_temporal(Some(
        DepthAnythingTemporalConfig::new().with_frames(FRAMES + 1),
    ));
    ErrorMatcher::malformed()
        .message_contains(&name)
        .assert_err(&check_video_depth_anything_tables(&wider, &tensors));
}

/// The toy, loaded from its `.pth` through the kit's interop (every
/// parameter loaded, nothing left but [`dropped`]), is upstream's on its 2
/// clips: its taps, its reassembled levels and its depth (positive
/// throughout, so every pixel is compared), whole and in chunks of 4 and of
/// 1 frames.
///
/// In f32 on the test device, held to [`F32_BOUND`]. In f64 on the CPU,
/// against the same run with its position table resampled, and its frame
/// attentions' tables computed, in float64 (`exact_*`; upstream resamples
/// in float32 whatever the model's dtype), held to [`F64_BOUND`].
#[test]
#[serial]
fn test_toy_is_upstreams() {
    let (device, _memory) = guarded_performance_device();
    let (model, fixture) = load_toy(&device);
    let images: Tensor<4> = fixture.io("images");
    let depth: Tensor<4> = fixture.io("depth");
    let lowest: f64 = depth.min().into_scalar();
    assert!(lowest > 0.0, "a positive map: {lowest:e}");
    let mut worst_f32: f64 = 0.0;
    for chunk in [None, Some(4), Some(1)] {
        for (name, actual) in answers(&model, images.clone(), chunk) {
            let gap = worst(actual, fixture.io(&name));
            eprintln!("f32 {name} (chunk {chunk:?}): off by at most {gap:.2e}");
            worst_f32 = worst_f32.max(gap);
        }
    }
    F32_BOUND.assert_holds(
        "the toy Video Depth Anything model in f32",
        worst_f32,
        &device,
    );

    let cpu = cpu_device();
    if !cpu.supports_dtype(DType::F64) {
        return;
    }
    let model = model.fork(&cpu).map(&mut DTypeMapper::new(DType::F64));
    let fixture = ToyFixture::load(
        testdata!(&format!("depth_anything/{TOY}.safetensors")),
        &cpu,
    );
    let images = fixture.io_as::<4>("images", DType::F64);
    let mut worst_f64: f64 = 0.0;
    for chunk in [None, Some(4)] {
        for (name, actual) in answers(&model, images.clone(), chunk) {
            assert_eq!(actual.dtype(), DType::F64, "{name}");
            let gap = worst(
                actual,
                fixture.io_as::<4>(&format!("exact_{name}"), DType::F64),
            );
            eprintln!("f64 {name} (chunk {chunk:?}): off by at most {gap:.2e}");
            worst_f64 = worst_f64.max(gap);
        }
    }
    F64_BOUND.assert_holds(
        "the toy Video Depth Anything model in f64 against upstream's",
        worst_f64,
        &cpu,
    );
}

/// The model in chunks of frames is the model whole, for every chunk from 1
/// frame to the batch: the backbone, the reassemble and the head see each
/// image alone, and the fusion, which mixes a clip's frames, runs whole.
/// The same but for kernels that round otherwise at another batch size:
/// measured bit for bit in f32 on wgpu and on CUDA, `8.3e-14` in f64 on the
/// CPU (on depths up to 19.5).
#[test]
#[serial]
fn test_chunked_is_whole() {
    let (device, _memory) = guarded_performance_device();
    let (model, fixture) = load_toy(&device);
    let images: Tensor<4> = fixture.io("images");
    let whole = model.forward(images.clone()).remove(0).remove(0);
    let batch = images.dims()[0];
    let mut worst_f32: f64 = 0.0;
    for chunk in 1..=batch {
        let chunked = model
            .forward_chunked(images.clone(), chunk)
            .remove(0)
            .remove(0);
        worst_f32 = worst_f32.max(worst(chunked, whole.clone()));
    }
    eprintln!("f32: chunks off by at most {worst_f32:.2e}");
    NamedBound::new("frame chunks in f32", 1e-4)
        .on_backend(TestBackend::Cuda, 1e-2)
        .assert_holds(
            "the toy in chunks against whole, in f32",
            worst_f32,
            &device,
        );

    let cpu = cpu_device();
    if !cpu.supports_dtype(DType::F64) {
        return;
    }
    let model = model.fork(&cpu).map(&mut DTypeMapper::new(DType::F64));
    let images = ToyFixture::load(
        testdata!(&format!("depth_anything/{TOY}.safetensors")),
        &cpu,
    )
    .io_as::<4>("images", DType::F64);
    let whole = model.forward(images.clone()).remove(0).remove(0);
    let mut worst_f64: f64 = 0.0;
    for chunk in 1..=batch {
        let chunked = model
            .forward_chunked(images.clone(), chunk)
            .remove(0)
            .remove(0);
        worst_f64 = worst_f64.max(worst(chunked, whole.clone()));
    }
    eprintln!("f64: chunks off by at most {worst_f64:.2e}");
    NamedBound::new("frame chunks in f64", 1e-12).assert_holds(
        "the toy in chunks against whole, in f64",
        worst_f64,
        &cpu,
    );
}
