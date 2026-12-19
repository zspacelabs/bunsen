//! Each row's model against the reference: the Depth Anything V2 rows on the
//! committed photos, the Video Depth Anything rows on the committed clip.

use std::sync::Arc;

use bunsen::{
    blocks::images::models::dense_prediction::DensePredictionModel,
    data::{
        formats::LoadPolicy,
        resources::ResourceCache,
    },
    kits::images::support::card::ImageModelConstruct,
    support::testing::guarded_performance_device,
};
use burn::tensor::{
    Device,
    FloatDType,
};
use validation_support::photos::{
    PreprocessGap,
    preprocess_gap,
};

use super::*;
use crate::dense_prediction::depth_anything::{
    checks::*,
    video::{
        VideoFixture,
        checks as video_checks,
        read_stream_fixture,
    },
};

/// `row`'s model, its weights loaded in f32 at least, against its fixture.
fn check_row(row: &str) {
    let (device, _memory) = guarded_performance_device();
    let fixture = read_fixture(row);
    let cache = weights_cache();
    let construct = load_row(
        row,
        &cache,
        &device,
        LoadPolicy::min_precision(FloatDType::F32),
    );
    let (model, card) = (&construct.model, &construct.card);
    check_card(row, model, card, &fixture);
    let inputs = FIXTURES.photo_inputs(row, &cache, &fixture.input_key, &fixture.photos, &device);

    let mut worst = Worst::default();
    let mut preprocessing = PreprocessGap::default();
    for (photo, (input, fixture_photo)) in PHOTOS.iter().zip(inputs.iter().zip(&fixture.photos)) {
        let what = format!("{row} {}", fixture_photo.header.stem);
        worst = worst.max(check_photo(
            &what,
            model,
            card,
            fixture_photo,
            input.clone(),
            f32_tolerances(&fixture),
        ));

        // bunsen's own preprocessing of the photo, against the reference's.
        let gap = preprocess_gap(&what, &card.transform, photo, &fixture_photo.header, input);
        preprocessing = preprocessing.max(gap);
        PREPROCESS.assert_holds(&what, gap, &device);
    }
    println!(
        "{row}: worst {worst:?}; preprocessing mean {:.4e} max {:.4e}",
        preprocessing.mean, preprocessing.max
    );
}

/// A Video Depth Anything row's model and card on `device`, its weights
/// loaded in f32 at least, and its fixture, its card checked against it; and
/// the weights cache.
fn load_video_row(
    row: &str,
    device: &Device,
) -> (
    Arc<ImageModelConstruct<DensePredictionModel>>,
    VideoFixture,
    ResourceCache,
) {
    let fixture = video::read_fixture(row);
    let cache = weights_cache();
    let construct = load_row(
        row,
        &cache,
        device,
        LoadPolicy::min_precision(FloatDType::F32),
    );
    video_checks::check_card(row, &construct.model, &construct.card, &fixture);
    (construct, fixture, cache)
}

/// The model check of a Video Depth Anything row: the reference's window
/// through the model, and bunsen's own preprocessing of the window's frames.
fn check_window_row(row: &str) {
    let (device, _memory) = guarded_performance_device();
    let (construct, fixture, cache) = load_video_row(row, &device);
    let (model, card) = (&construct.model, &construct.card);
    let window = video::FIXTURES
        .open_inputs(&cache, &fixture.input_key)
        .input("window");
    assert_eq!(
        window.sha256,
        fixture.input_sha256,
        "{row}: the local window input is not the fixture's; {}",
        video::FIXTURES.how_to_make()
    );
    let input = window.to_tensor(&device);
    let gap = video_checks::preprocess_gap(
        &fixture,
        card,
        video_checks::clip_frames(&fixture.frame_sha256, &cache),
        input.clone(),
        &device,
    );
    video_checks::PREPROCESS.assert_holds(row, gap, &device);
    let worst = video_checks::check_window(
        row,
        model,
        card,
        &fixture,
        input,
        &video_checks::f32_tolerances(&fixture).window,
    );
    println!(
        "{row}: window worst {worst:.3e}; preprocessing mean {:.4e} max {:.4e}",
        gap.mean, gap.max
    );
}

/// The video check of a Video Depth Anything row: the clip's frames from
/// their directory through the video driver.
fn check_clip_row(row: &str) {
    let (device, _memory) = guarded_performance_device();
    let (construct, fixture, cache) = load_video_row(row, &device);
    let worst = video_checks::check_video(
        row,
        &construct.model,
        &construct.card,
        &fixture,
        video_checks::clip_frames(&fixture.frame_sha256, &cache),
        &device,
        &video_checks::f32_tolerances(&fixture).video,
    );
    println!("{row}: video worst {worst:.3e}");
}

/// The stream check of a Video Depth Anything row: the clip's frames from
/// their directory through the streaming driver, a frame at a time.
fn check_stream_row(row: &str) {
    let (device, _memory) = guarded_performance_device();
    let (construct, fixture, cache) = load_video_row(row, &device);
    let stream = read_stream_fixture(row);
    assert_eq!(
        (&stream.frame_sha256, stream.input_hw, stream.metric),
        (&fixture.frame_sha256, fixture.input_hw, fixture.metric),
        "{row}: the stream fixture is of the row's clip, input size and head"
    );
    let worst = video_checks::check_stream(
        row,
        &construct.model,
        &construct.card,
        &stream,
        video_checks::clip_frames(&stream.frame_sha256, &cache),
        &device,
        &video_checks::f32_tolerances(&fixture).stream,
    );
    println!("{row}: stream worst {worst:.3e}");
}

/// The Depth Anything V2 rows, against `transformers`; the Video Depth
/// Anything rows, against upstream's code.
mod depth_anything {
    use super::*;

    depth_anything_rows!(check_row);

    /// The model check: the reference's window through the model.
    mod window {
        use super::*;

        video_depth_anything_rows!(check_window_row);
    }

    /// The video check: the clip through the video driver.
    mod clip {
        use super::*;

        video_depth_anything_rows!(check_clip_row);
    }

    /// The stream check: the clip through the streaming driver.
    mod stream {
        use super::*;

        video_depth_anything_rows!(check_stream_row);
    }
}
