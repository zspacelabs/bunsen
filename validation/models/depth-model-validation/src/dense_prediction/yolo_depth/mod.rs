//! # Depth model validation
//!
//! bunsen's depth estimators against the `ultralytics` package: the
//! `yolo_depth` kit's rows (`ultralytics/yolo26n-depth` …), parameterised by
//! catalog row. Their fixtures come from
//! `validation/tools/agpl/gen_ultralytics_depth_fixtures.py` (AGPL-3.0).
//!
//! The images are the workspace's committed CC0 photos
//! ([`PHOTOS`]). What is committed is what the reference
//! computes from them, per row, in
//! `testdata/dense_prediction/yolo_depth/<segment>.safetensors`
//! ([`RowFixture`]): the model's map summarised (its statistics, and its
//! average over `8x8` blocks) and the source's depth map summarised (its
//! statistics, and a `32x32` grid of its pixels). The reference's
//! preprocessed inputs are pixels, and stay in the local cache
//! ([`FIXTURES`]).
//!
//! ## Making the fixtures
//!
//! A fresh checkout runs two steps before the checks can run:
//!
//! 1. `cargo run -p depth-model-validation --features checkpoints --bin
//!    depth-fixture-plan > plan.json`: resolves each row through bunsen,
//!    fetches its release file into the cache, and writes the plan: each row's
//!    checkpoint path, eval transform, and where its inputs and fixture go, and
//!    the photos.
//! 2. `python -I validation/tools/agpl/gen_ultralytics_depth_fixtures.py
//!    plan.json`, in the `ultralytics` venv: the package reads the same files,
//!    writes the preprocessed inputs into the cache and each row's fixture into
//!    `testdata/dense_prediction/yolo_depth/`.
//!
//! Step 2 rewrites every committed fixture it covers (`git diff` shows which
//! changed); on another machine it only fills the cache.
//!
//! ## The checks
//!
//! Per row (`models::<segment>`), per photo, on the reference's
//! preprocessed input (its digest the fixture's): bunsen's depth map at
//! stride 4, its statistics and its block averages; and the source's depth
//! map through the driver, its statistics and its grid of pixels; each
//! relative to the reference's. bunsen's own preprocessing of the same photo
//! is held to the reference's input: the same size, and the pixels at a
//! tolerance, so a decoder difference never hides in the model check.

/// The family's rows, fixtures and loaders, shared by its checks.
#[macro_use]
mod support;

pub use support::*;

#[cfg(feature = "checkpoints")]
pub mod checks;

#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod models;
