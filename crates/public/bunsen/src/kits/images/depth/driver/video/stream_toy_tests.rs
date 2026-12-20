//! The streaming driver against upstream's streaming mode, on the toy Video
//! Depth Anything model at upstream's window.
//!
//! `testdata/depth_anything/video_depth_anything_stream_toy.safetensors` is
//! upstream's `infer_video_depth_one` on the toy model of
//! `video_depth_anything_toy.pth` (a 16-wide `DINOv2` of five layers, its
//! four motion modules here at the streaming window of 32 frames), over 44
//! frames, past the `gap` (41), in float64
//! (`validation/tools/gen_video_depth_anything_toy_fixtures.py`). Each frame
//! is a `[3, 28, 42]` model input mixed from the fixture's five bases
//! ([`frame`]), its source 20x30 (each depth map resized to it).

use alloc::{
    string::String,
    vec,
    vec::Vec,
};

use burn::{
    module::Module,
    tensor::{
        DType,
        Device,
        Tensor,
        module::interpolate,
    },
};
use serial_test::serial;

use super::{
    VideoDepthStreamCaches,
    VideoDepthStreamConfig,
    VideoDepthStreamer,
    try_stream_video_depth,
};
use crate::{
    blocks::images::{
        models::dense_prediction::DensePredictionModel,
        patching::pos_embed_resample::PosEmbedResample,
    },
    burner::module::{
        DTypeMapper,
        ModuleInit,
        module_param_shapes,
    },
    data::formats::read_pytorch_tensors,
    errors::{
        BunsenError,
        testing::ErrorMatcher,
    },
    kits::images::{
        depth::{
            depth_anything::{
                DepthAnythingContractConfig,
                DepthAnythingTemporalConfig,
                VIDEO_DEPTH_ANYTHING_FRAMES,
                interop::video_depth_anything::load_video_depth_anything_tensors,
            },
            driver::{
                DepthMap,
                testing::{
                    toy_depth_model,
                    toy_depth_model_card,
                },
            },
        },
        support::{
            card::ImageModelCard,
            transform::{
                ImageEvalTransformConfig,
                ImageGeometry,
            },
            vit::ViTContractConfig,
        },
    },
    support::testing::{
        NamedBound,
        TestBackend,
        ToyFixture,
        cpu_device,
        guarded_performance_device,
        testdata,
    },
};

/// The frames the fixture streams: past the gap, the cache list's second
/// entry off the first frame's copies for the last two.
const STREAMED: usize = 44;

/// The frames' sources' `[height, width]`.
const SOURCE: [usize; 2] = [20, 30];

/// The model inputs' `[height, width]`: a 2x3 patch grid.
const INPUT: [usize; 2] = [28, 42];

/// The toy's policy, at upstream's streaming window of 32 frames: a `DINOv2`
/// of 28x28 images in 14x14 patches, 16 wide, five layers of two heads,
/// layer scale, its table resampled by upstream `DINOv2`'s scale and offset;
/// tapped at 0, 1, 3 and 4, reassembled to 8, 16, 32 and 32, fused at 32.
fn toy_policy() -> DepthAnythingContractConfig {
    DepthAnythingContractConfig::new(
        ViTContractConfig::new(28, 14, 16, 5, 2, 0).with_layer_scale(true),
        vec![0, 1, 3, 4],
        vec![8, 16, 32, 32],
        32,
    )
    .with_pos_resample(PosEmbedResample::ScaleOffset { offset: 0.1 })
    .with_temporal(Some(DepthAnythingTemporalConfig::new()))
}

/// The toy model on `device`, its weights the `.pth`'s (its 3-frame position
/// tables left out: the frame attentions compute theirs), every parameter
/// loaded; and its card, the policy's depth task.
fn load_toy(device: &Device) -> (DensePredictionModel, ImageModelCard) {
    let policy = toy_policy();
    let mut model: DensePredictionModel = policy.init(device);
    let tensors = read_pytorch_tensors(&testdata!("depth_anything/video_depth_anything_toy.pth"))
        .expect("read the toy's .pth")
        .into_iter()
        .filter(|t| !t.name.ends_with(".pos_encoder.pe"));
    let loaded =
        load_video_depth_anything_tensors(&mut model, &policy, tensors).expect("load the toy");
    let mut expected: Vec<String> = module_param_shapes(&model)
        .into_iter()
        .map(|p| p.path)
        .collect();
    let mut applied = loaded.applied;
    expected.sort();
    applied.sort();
    assert_eq!(applied, expected, "every parameter loads");
    let card = ImageModelCard::new(ImageEvalTransformConfig::new()).with_task(policy.depth_card());
    (model, card)
}

/// The fixture on `device`.
fn fixture(device: &Device) -> ToyFixture {
    ToyFixture::load(
        testdata!("depth_anything/video_depth_anything_stream_toy.safetensors"),
        device,
    )
}

/// The stream's frame `k`: `bases[k % 5] + (k / 16) · bases[(k + 2) % 5]`,
/// as the fixture's generator mixes it (the weight exact in binary).
fn frame(
    bases: &Tensor<4>,
    k: usize,
) -> Tensor<3> {
    let n = bases.dims()[0];
    let base = |i: usize| bases.clone().narrow(0, i % n, 1).squeeze_dim::<3>(0);
    base(k) + base(k + 2).mul_scalar(k as f64 / 16.0)
}

/// Each frame's geometry: its 20x30 source resized whole to the 28x42 input.
fn geometry() -> ImageGeometry {
    ImageGeometry {
        source: SOURCE,
        resized: INPUT,
        offset: [0, 0],
        input: INPUT,
    }
}

/// The largest absolute difference of the maps from the fixture's
/// `[frames, h, w]` `expected`.
fn worst(
    maps: &[DepthMap],
    expected: &[f64],
) -> f64 {
    let values: Vec<f64> = maps
        .iter()
        .flat_map(|m| m.values().iter().map(|&v| f64::from(v)))
        .collect();
    assert_eq!(values.len(), expected.len());
    values
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

/// The f32 bound against upstream, on depths of 3.2 to 21.4: measured
/// `4.7e-4` on wgpu (most frames within `7e-5`; frames 12 and 37, `4.7e-4`
/// and `3.5e-4`, are where the untrained toy amplifies rounding most), and
/// `3.6e-1` on CUDA, whose f32 matmuls run in TF32 (the same frames amplify
/// its 10-bit mantissa's rounding).
const F32_BOUND: NamedBound = NamedBound::new("Video Depth Anything's f32 stream toy", 1.5e-3)
    .on_backend(TestBackend::Cuda, 1.0);

/// The f64 bound against upstream (measured: `8.6e-13`, on depths up to
/// 21.4; the frames the f32 run is furthest on are this run's too).
const F64_BOUND: NamedBound = NamedBound::new("Video Depth Anything's f64 stream toy", 3e-12);

/// The toy streamed through the driver, a frame at a time in f32 on the test
/// device, is upstream's `infer_video_depth_one`: a map per frame at the
/// source's size, as each frame is read; the cache list is upstream's, 42
/// caches past the gap. Held to [`F32_BOUND`].
#[test]
#[serial]
fn test_stream_toy_is_upstreams_in_f32() {
    let (device, _memory) = guarded_performance_device();
    let (model, card) = load_toy(&device);
    let fixture = fixture(&device);
    let bases: Tensor<4> = fixture.io("bases");
    let expected: Vec<f64> = fixture
        .io_as::<3>("maps", DType::F64)
        .into_data()
        .try_to_vec::<f64>()
        .unwrap();
    let inputs = (0..STREAMED).map(|k| Ok((frame(&bases, k), geometry())));
    let mut stream =
        try_stream_video_depth(&model, &card, inputs, &VideoDepthStreamConfig::new()).unwrap();
    let mut maps = Vec::new();
    while let Some(map) = stream.next() {
        maps.push(map.unwrap());
        assert_eq!(stream.frames_streamed(), maps.len(), "a map per frame read");
    }
    assert_eq!(maps.len(), STREAMED);
    assert!(maps.iter().all(|m| m.size() == SOURCE));
    assert_eq!(
        stream.caches_held(),
        42,
        "the first frame's, and the last 41"
    );
    let gap = worst(&maps, &expected);
    eprintln!("f32 stream: off by at most {gap:.2e}");
    F32_BOUND.assert_holds("the toy streamed in f32", gap, &device);
}

/// The toy streamed in f64 on the CPU, by the streamer's cache schedule
/// ([`VideoDepthStreamCaches`]) and the card's resize to the source, is
/// upstream's float64 run. Held to [`F64_BOUND`].
#[test]
#[serial]
fn test_stream_toy_is_upstreams_in_f64() {
    let cpu = cpu_device();
    if !cpu.supports_dtype(DType::F64) {
        return;
    }
    let (model, card) = load_toy(&cpu);
    let model = model.map(&mut DTypeMapper::new(DType::F64));
    let fixture = fixture(&cpu);
    let bases = fixture.io_as::<4>("bases", DType::F64);
    let expected = fixture.io_as::<3>("maps", DType::F64);
    let resize = card.depth().resize.options(SOURCE);
    let mut caches = VideoDepthStreamCaches::try_new(
        VIDEO_DEPTH_ANYTHING_FRAMES,
        &VideoDepthStreamConfig::new(),
    )
    .unwrap();
    let mut gap: f64 = 0.0;
    for k in 0..STREAMED {
        let (mut maps, cache) =
            model.forward_streaming(frame(&bases, k).unsqueeze_dim(0), &caches.history());
        caches.push(cache);
        let map = maps.remove(0).remove(0);
        assert_eq!(map.dtype(), DType::F64);
        // The whole input is the source's: the card's resize to its size, in
        // f64 (the driver's maps are f32).
        let map = interpolate(map, resize.clone()).squeeze_dim::<3>(0);
        assert_eq!(map.dtype(), DType::F64);
        let want = expected.clone().narrow(0, k, 1);
        let frame_gap: f64 = (map - want).abs().max().into_scalar();
        gap = gap.max(frame_gap);
    }
    assert_eq!(caches.len(), 42);
    eprintln!("f64 stream: off by at most {gap:.2e}");
    F64_BOUND.assert_holds("the toy streamed in f64 against upstream's", gap, &cpu);
}

/// A model of single images, and a card with no depth task, are refused up
/// front; an input's error, or a frame of another size than the first, ends
/// the stream in its place; a refused frame leaves the streamer as it was.
#[test]
#[serial]
fn test_stream_refusals() {
    let device = cpu_device();
    let config = VideoDepthStreamConfig::new();
    let (image_model, image_card) = (toy_depth_model(), toy_depth_model_card());
    ErrorMatcher::unsupported()
        .message_contains("single images")
        .assert_err(&try_stream_video_depth(&image_model, &image_card, [], &config).map(|_| ()));

    let (model, card) = load_toy(&device);
    let bare = ImageModelCard::new(card.transform.clone());
    ErrorMatcher::unsupported()
        .message_contains("no depth task")
        .assert_err(&try_stream_video_depth(&model, &bare, [], &config).map(|_| ()));
    ErrorMatcher::constraint()
        .message_contains("gap (29) must be >= frames - 2 (30)")
        .assert_err(
            &try_stream_video_depth(&model, &card, [], &config.clone().with_gap(29)).map(|_| ()),
        );

    let bases: Tensor<4> = fixture(&device).io("bases");
    let items: Vec<_> = try_stream_video_depth(
        &model,
        &card,
        [
            Ok((frame(&bases, 0), geometry())),
            Err(BunsenError::malformed("a bad frame")),
            Ok((frame(&bases, 1), geometry())),
        ],
        &config,
    )
    .unwrap()
    .collect();
    assert_eq!(items.len(), 2, "the stream ends at its error");
    assert!(items[0].is_ok());
    ErrorMatcher::malformed()
        .message_contains("a bad frame")
        .assert_err(&items[1]);

    let mut streamer = VideoDepthStreamer::try_new(&model, &card, &config).unwrap();
    streamer
        .try_push_frame(frame(&bases, 0), geometry())
        .unwrap();
    let wider = bases
        .clone()
        .narrow(3, 0, 28)
        .narrow(0, 0, 1)
        .squeeze_dim::<3>(0);
    let other = ImageGeometry {
        resized: [28, 28],
        input: [28, 28],
        ..geometry()
    };
    ErrorMatcher::constraint()
        .message_contains("inputs[1]")
        .message_contains("share one geometry")
        .assert_err(&streamer.try_push_frame(wider, other));
    assert_eq!(
        (streamer.frames_streamed(), streamer.caches_held()),
        (1, 32),
        "a refused frame leaves the streamer as it was"
    );
    ErrorMatcher::constraint()
        .message_contains("an input of its geometry's size")
        .assert_err(&streamer.try_push_frame(frame(&bases, 1), other));
    streamer
        .try_push_frame(frame(&bases, 1), geometry())
        .unwrap();
    assert_eq!(streamer.frames_streamed(), 2);
}

/// A frame source streams through the card's eval transform: the same maps
/// as its eval inputs streamed.
#[cfg(feature = "images")]
#[test]
#[serial]
fn test_stream_frames() {
    use burn::tensor::Distribution;

    use super::try_stream_video_depth_frames;
    use crate::{
        kits::images::support::{
            frames::{
                ImageFrameSource,
                ImageTensorFrames,
            },
            transform::{
                ImageCropMode,
                ImageFitRule,
                ImageInterpolation,
            },
        },
        support::testing::seeded_tensor,
    };

    let device = cpu_device();
    let (model, mut card) = load_toy(&device);
    card.transform = ImageEvalTransformConfig::new()
        .with_size([28, 28])
        .with_crop_pct(1.0)
        .with_crop_mode(ImageCropMode::FitMultiple {
            multiple: 14,
            rule: ImageFitRule::LowerBound,
        })
        .with_interpolation(ImageInterpolation::BicubicUnaliased);
    let [h, w] = SOURCE;
    let clip = || {
        ImageTensorFrames::try_new(seeded_tensor::<4>(
            5,
            [3, 3, h, w],
            Distribution::Uniform(0.0, 1.0),
            &device,
        ))
        .unwrap()
    };
    let config = VideoDepthStreamConfig::new();
    let maps: Vec<DepthMap> =
        try_stream_video_depth_frames(&model, &card, clip(), &device, &config)
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
    let inputs = clip().eval_inputs(&card.transform, &device);
    let expected: Vec<DepthMap> = try_stream_video_depth(&model, &card, inputs, &config)
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(maps.len(), 3);
    assert!(maps.iter().all(|m| m.size() == SOURCE));
    assert_eq!(
        maps.iter().map(|m| m.values().to_vec()).collect::<Vec<_>>(),
        expected
            .iter()
            .map(|m| m.values().to_vec())
            .collect::<Vec<_>>()
    );
}
