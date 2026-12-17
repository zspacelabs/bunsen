//! # Detection model validation
//!
//! bunsen's object detectors against the `ultralytics` package: the `yolo`
//! kit's detector rows (`ultralytics/yolov8n` …, `ultralytics/yolo11n` …,
//! `ultralytics/yolo26n` …) and segmenter rows (`ultralytics/yolo26n-seg` …),
//! parameterised by catalog row. A `YOLO26` row is held in its default mode,
//! top-k on its second tower copy, and its suppression on the first beside
//! it; a segmenter's detections carry their masks in both. Their fixtures come
//! from `validation/tools/agpl/gen_ultralytics_det_fixtures.py` (AGPL-3.0).
//!
//! The images are the workspace's committed CC0 photos
//! ([`PHOTOS`]): a dog, a cat, a pizza, a bus and bananas
//! are COCO classes, so every row finds something, and a goldfish, which is
//! not one. What is committed is what the reference computes from them, per
//! row, in `testdata/dense_prediction/yolo_det/<segment>.safetensors`
//! ([`RowFixture`]). The reference's preprocessed inputs are pixels, and stay
//! in the local cache ([`FIXTURES`]).
//!
//! ## Making the fixtures
//!
//! A fresh checkout runs two steps before the checks can run:
//!
//! 1. `cargo run -p detection-model-validation --features checkpoints --bin
//!    detection-fixture-plan > plan.json`: resolves each row through bunsen,
//!    fetches its release file into the cache, and writes the plan: each row's
//!    checkpoint path, eval transform, and where its inputs and fixture go, and
//!    the photos.
//! 2. `python -I validation/tools/agpl/gen_ultralytics_det_fixtures.py
//!    plan.json`, in the `ultralytics` venv: the package reads the same files,
//!    writes the preprocessed inputs into the cache and each row's fixture into
//!    `testdata/dense_prediction/yolo_det/`.
//!
//! Step 2 rewrites every committed fixture it covers (`git diff` shows which
//! changed); on another machine it only fills the cache.
//!
//! ## The checks
//!
//! Per row (`models::<segment>`), per photo, on the reference's
//! preprocessed input (its digest the fixture's): bunsen's raw maps, as
//! each channel's mean and mean absolute value over every point; its decoded
//! boxes and class scores at the reference's best points; and its
//! detections, through the card's selection and back to the photo's pixels,
//! against the reference's as a set. A segmenter's mask coefficients and
//! prototypes are held as its raw maps are, and its detections come through
//! the driver, each matched detection's mask against the reference's by
//! `IoU`. bunsen's own preprocessing of the same
//! photo is held to the reference's input: the same size, and the pixels at
//! a tolerance, so a decoder difference never hides in the model check.

/// The family's rows, fixtures and loaders, shared by its checks.
#[macro_use]
mod support;

pub use support::*;

#[cfg(feature = "checkpoints")]
pub mod checks;

#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod models;
