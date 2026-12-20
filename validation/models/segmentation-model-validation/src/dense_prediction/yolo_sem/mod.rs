//! # Segmentation model validation
//!
//! bunsen's semantic segmenters against the `ultralytics` package: the
//! `yolo_sem` kit's rows (`ultralytics/yolo26n-sem` …), parameterised by
//! catalog row. Their fixtures come from
//! `validation/tools/agpl/gen_ultralytics_sem_fixtures.py` (AGPL-3.0).
//!
//! The images are the workspace's committed CC0 photos
//! ([`PHOTOS`]). The rows are trained on street scenes
//! (Cityscapes); the bus is one, the rest are not, and every photo gets a
//! class map all the same. What is committed is what the reference computes
//! from them, per row, in
//! `testdata/dense_prediction/yolo_sem/<segment>.safetensors` ([`RowFixture`]).
//! The reference's preprocessed inputs are pixels, and stay in the local
//! cache ([`FIXTURES`]).
//!
//! ## Making the fixtures
//!
//! A fresh checkout runs two steps before the checks can run:
//!
//! 1. `cargo run -p segmentation-model-validation --features checkpoints --bin
//!    segmentation-fixture-plan > plan.json`: resolves each row through bunsen,
//!    fetches its release file into the cache, and writes the plan: each row's
//!    checkpoint path, eval transform, and where its inputs and fixture go, and
//!    the photos.
//! 2. `python -I validation/tools/agpl/gen_ultralytics_sem_fixtures.py
//!    plan.json`, in the `ultralytics` venv: the package reads the same files,
//!    writes the preprocessed inputs into the cache and each row's fixture into
//!    `testdata/dense_prediction/yolo_sem/`.
//!
//! Step 2 rewrites every committed fixture it covers (`git diff` shows which
//! changed); on another machine it only fills the cache.
//!
//! ## The checks
//!
//! Per row (`models::<segment>`), per photo, on the reference's
//! preprocessed input (its digest the fixture's): bunsen's class logits, as
//! each class's mean and mean absolute value over the map; and its class
//! map, through the driver, against the reference's at every pixel but its
//! near ties. bunsen's own preprocessing of the same photo is held to the
//! reference's input: the same size, and the pixels at a tolerance, so a
//! decoder difference never hides in the model check.

/// The family's rows, fixtures and loaders, shared by its checks.
#[macro_use]
mod support;

pub use support::*;

#[cfg(feature = "checkpoints")]
pub mod checks;

#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod models;
