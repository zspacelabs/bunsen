//! The video depth driver end to end, on a toy Video Depth Anything model of
//! Video Depth Anything's window (32 frames), untrained, through a frame
//! source.

use alloc::{
    vec,
    vec::Vec,
};

use burn::{
    Tensor,
    tensor::Distribution,
};
use image::DynamicImage;
use serial_test::serial;

use super::{
    VideoDepthConfig,
    try_estimate_video_depth,
    try_estimate_video_depth_frames,
};
use crate::{
    blocks::images::{
        models::dense_prediction::DensePredictionModel,
        patching::pos_embed_resample::PosEmbedResample,
    },
    burner::module::ModuleInit,
    errors::{
        BunsenError,
        BunsenResult,
        testing::ErrorMatcher,
    },
    kits::images::{
        depth::{
            depth_anything::{
                DepthAnythingContractConfig,
                DepthAnythingTemporalConfig,
            },
            driver::{
                DepthMap,
                testing::{
                    toy_depth_model,
                    toy_depth_model_card,
                },
                try_estimate_depth,
            },
        },
        support::{
            card::{
                DepthKind,
                ImageModelCard,
            },
            dense::ImageDensePredictor,
            eval::try_eval_input_with_geometry,
            frames::{
                ImageFrameSource,
                ImageTensorFrames,
            },
            transform::{
                ImageCropMode,
                ImageEvalTransformConfig,
                ImageFitRule,
                ImageInterpolation,
            },
            vit::ViTContractConfig,
        },
    },
    support::testing::{
        cpu_device,
        seeded_tensor,
    },
};

/// The clip's frames: three windows, the last part fill.
const CLIP: usize = 50;

/// The frames' `[height, width]`: 28x42 inputs, a 2x3 patch grid.
const SOURCE: [usize; 2] = [20, 30];

/// A toy Video Depth Anything model, seeded: a 16-wide `DINOv2` of five
/// layers in 14x14 patches, reassembled to 8, 16, 32 and 32, fused at 32,
/// temporal over Video Depth Anything's 32 frames; and its card, the frames
/// fit to a multiple of 14 at least 28 a side.
fn toy() -> (DensePredictionModel, ImageModelCard) {
    let device = cpu_device();
    device.seed(31);
    let policy = DepthAnythingContractConfig::new(
        ViTContractConfig::new(28, 14, 16, 5, 2, 0).with_layer_scale(true),
        vec![0, 1, 3, 4],
        vec![8, 16, 32, 32],
        32,
    )
    .with_pos_resample(PosEmbedResample::ScaleOffset { offset: 0.1 })
    .with_temporal(Some(DepthAnythingTemporalConfig::new()));
    let card = ImageModelCard::new(
        ImageEvalTransformConfig::new()
            .with_size([28, 28])
            .with_crop_pct(1.0)
            .with_crop_mode(ImageCropMode::FitMultiple {
                multiple: 14,
                rule: ImageFitRule::LowerBound,
            })
            .with_interpolation(ImageInterpolation::BicubicUnaliased),
    )
    .with_task(policy.depth_card());
    (policy.init(&device), card)
}

/// The clip: `[CLIP, 3, 20, 30]` seeded pixels in `[0, 1)`.
fn clip() -> ImageTensorFrames {
    let [h, w] = SOURCE;
    ImageTensorFrames::try_new(seeded_tensor::<4>(
        5,
        [CLIP, 3, h, w],
        Distribution::Uniform(0.0, 1.0),
        &cpu_device(),
    ))
    .unwrap()
}

/// The largest difference of two clips' maps, over the larger magnitude.
fn relative_gap(
    a: &[DepthMap],
    b: &[DepthMap],
) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .flat_map(|(a, b)| a.values().iter().zip(b.values()))
        .map(|(&a, &b)| (a - b).abs() / a.abs().max(b.abs()).max(1.0))
        .fold(0.0, f32::max)
}

/// A clip through the frame source: one map per frame at the source's size,
/// each yielded when its window has read its frames (24 after the first
/// window's 32, then 22 after each next window's); the first window's
/// first 24 the image driver's maps of the clip's first 32 frames; chunked
/// and whole the same maps.
#[test]
#[serial]
fn test_a_clip_through_the_driver() {
    let device = cpu_device();
    let (model, card) = toy();
    assert_eq!(model.dense_frames(), Some(32));

    let mut chunked = Vec::new();
    let mut estimates =
        try_estimate_video_depth_frames(&model, &card, clip(), &device, &VideoDepthConfig::new())
            .unwrap();
    while let Some(map) = estimates.next() {
        let frame = chunked.len();
        let window = if frame < 24 { 0 } else { (frame - 2) / 22 };
        assert_eq!(
            estimates.frames_read(),
            (32 + 22 * window).min(CLIP),
            "frame {frame} yielded after reading"
        );
        chunked.push(map.unwrap());
    }
    assert_eq!(chunked.len(), CLIP);
    assert!(chunked.iter().all(|m| m.size() == SOURCE));
    assert!(chunked.iter().flat_map(|m| m.values()).all(|v| *v >= 0.0));

    let whole: Vec<DepthMap> = try_estimate_video_depth_frames(
        &model,
        &card,
        clip(),
        &device,
        &VideoDepthConfig::new().with_frame_chunk(32),
    )
    .unwrap()
    .collect::<BunsenResult<_>>()
    .unwrap();
    let gap = relative_gap(&chunked, &whole);
    eprintln!("chunked vs whole: {gap:.3e}");
    assert!(gap <= 1e-5, "chunked vs whole: {gap:e}");

    // The first window, as the image driver runs a batch of one clip.
    let (inputs, geometry): (Vec<_>, Vec<_>) = clip()
        .take(32)
        .map(|frame| {
            try_eval_input_with_geometry(
                &card.transform,
                &DynamicImage::ImageRgb8(frame.unwrap()),
                &device,
            )
            .unwrap()
        })
        .unzip();
    let first = try_estimate_depth(&model, &card, Tensor::stack(inputs, 0), &geometry).unwrap();
    let gap = relative_gap(&chunked[..24], &first[..24]);
    eprintln!("first window vs the image driver: {gap:.3e}");
    assert!(gap <= 1e-5, "first window vs the image driver: {gap:e}");
}

/// A metric card's windows are not aligned: each frame past the first
/// window's but the blended ones is its window's own map.
#[test]
#[serial]
fn test_a_metric_card_is_not_aligned() {
    let device = cpu_device();
    let (model, mut card) = toy();
    card.try_depth_mut().unwrap().kind = DepthKind::Metric;
    let config = VideoDepthConfig::new().with_frame_chunk(32);
    let maps: Vec<DepthMap> =
        try_estimate_video_depth_frames(&model, &card, clip(), &device, &config)
            .unwrap()
            .collect::<BunsenResult<_>>()
            .unwrap();
    // The second window: frames 0, 12 and 24..32 re-fed from the first,
    // then frames 32..54 (the clip's 32..50, then frame 49 repeated).
    let inputs: Vec<_> = clip()
        .eval_inputs(&card.transform, &device)
        .map(Result::unwrap)
        .collect();
    let picks: Vec<usize> = [0, 12]
        .into_iter()
        .chain(24..32)
        .chain(32..54)
        .map(|f: usize| f.min(CLIP - 1))
        .collect();
    let images = Tensor::stack(picks.iter().map(|&f| inputs[f].0.clone()).collect(), 0);
    let geometry = vec![inputs[0].1; 32];
    let window = try_estimate_depth(&model, &card, images, &geometry).unwrap();
    // Positions 10.. are frames 32.., unscaled; frames 32..46 are final in
    // window 1 (46 = 22 + 32 - 8).
    let gap = relative_gap(&maps[32..46], &window[10..24]);
    assert!(gap <= 1e-5, "metric frames vs their window: {gap:e}");
}

/// A model of single images, a card with no depth task and a schedule the
/// window breaks are refused up front; an input's error ends the clip, and
/// a frame of another size than the first is refused in its place.
#[test]
#[serial]
fn test_refusals() {
    let device = cpu_device();
    let config = VideoDepthConfig::new();
    let (image_model, image_card) = (toy_depth_model(), toy_depth_model_card());
    ErrorMatcher::unsupported()
        .message_contains("single images")
        .assert_err(&try_estimate_video_depth(&image_model, &image_card, [], &config).map(|_| ()));

    let (model, card) = toy();
    let bare = ImageModelCard::new(card.transform.clone());
    ErrorMatcher::unsupported()
        .message_contains("no depth task")
        .assert_err(&try_estimate_video_depth(&model, &bare, [], &config).map(|_| ()));
    ErrorMatcher::constraint().assert_err(
        &try_estimate_video_depth(&model, &card, [], &config.clone().with_blend(9)).map(|_| ()),
    );

    // An empty clip has no maps.
    assert_eq!(
        try_estimate_video_depth(&model, &card, [], &config)
            .unwrap()
            .count(),
        0
    );

    let mut inputs: Vec<_> = clip()
        .eval_inputs(&card.transform, &device)
        .take(3)
        .collect();
    inputs.push(Err(BunsenError::malformed("a bad frame")));
    let items: Vec<_> = try_estimate_video_depth(&model, &card, inputs, &config)
        .unwrap()
        .collect();
    assert_eq!(items.len(), 1);
    ErrorMatcher::malformed()
        .message_contains("a bad frame")
        .assert_err(&items[0]);

    let mut inputs: Vec<_> = clip()
        .eval_inputs(&card.transform, &device)
        .take(2)
        .collect();
    let [h, w] = SOURCE;
    let other = ImageTensorFrames::try_new(seeded_tensor::<4>(
        6,
        [1, 3, h + 10, w],
        Distribution::Uniform(0.0, 1.0),
        &device,
    ))
    .unwrap();
    inputs.extend(other.eval_inputs(&card.transform, &device));
    let items: Vec<_> = try_estimate_video_depth(&model, &card, inputs, &config)
        .unwrap()
        .collect();
    assert_eq!(items.len(), 1);
    ErrorMatcher::constraint()
        .message_contains("inputs[2]")
        .message_contains("share one geometry")
        .assert_err(&items[0]);
}
