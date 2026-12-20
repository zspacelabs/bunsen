//! # Depth Anything validation
//!
//! bunsen's `depth_anything` kit against `transformers`' own
//! `DepthAnythingForDepthEstimation` and `DPTImageProcessor`: the relative
//! Depth Anything V2 rows (`depth-anything/depth-anything-v2-small` …) and the
//! metric ones (`depth-anything/depth-anything-v2-metric-indoor-small` …),
//! parameterised by catalog row. Their fixtures come from
//! `validation/tools/gen_depth_anything_fixtures.py`. The Video Depth Anything
//! rows, against upstream's own code over a clip, are [`video`]'s.
//!
//! The images are the workspace's committed CC0 photos ([`PHOTOS`]), each
//! fitted with its aspect kept, each side a multiple of 14 near 518: five
//! landscape inputs and a portrait one. What is committed is what the
//! reference computes from them, per row, in
//! `testdata/dense_prediction/depth_anything/<segment>.safetensors`
//! ([`RowFixture`]): the model's map summarised (its statistics, and its
//! average over `14x14` blocks) and the source's depth map summarised (its
//! statistics, and a `32x32` grid of its pixels). The reference's
//! preprocessed inputs are pixels, and stay in the local cache
//! ([`FIXTURES`]).
//!
//! ## Making the fixtures
//!
//! A fresh checkout runs two steps before the checks can run:
//!
//! 1. `cargo run -p depth-model-validation --features checkpoints --bin
//!    depth-fixture-plan > plan.json`: resolves each row of the crate through
//!    bunsen, fetches its files into the cache, and writes the plan: each row's
//!    family, checkpoint and `config.json` paths, eval transform, and where its
//!    inputs and fixture go, and the photos.
//! 2. `python -I validation/tools/gen_depth_anything_fixtures.py plan.json`, in
//!    the `transformers` venv: the reference reads the same files, writes the
//!    preprocessed inputs into the cache and each of the family's rows'
//!    fixtures into `testdata/dense_prediction/depth_anything/`.
//!
//! Step 2 rewrites every committed fixture it covers (`git diff` shows which
//! changed); on another machine it only fills the cache.
//!
//! ## The checks
//!
//! Per row (`models::<publisher>::<segment>`), per photo, on the reference's
//! preprocessed input (its digest the fixture's): bunsen's relative inverse
//! depth, or its depth in metres, at the input's size, its statistics and its
//! block averages; and the source's depth map through the driver (bicubic,
//! half-pixel, as `post_process_depth_estimation`), its statistics and its
//! grid of pixels. Each value is compared over the reference map's greatest
//! value: a relative depth has no unit, and its far pixels are near 0; a
//! metric depth's rounding grows with the photo's depths, so the peak is its
//! scale too. The metric rows have their own bounds (`checks::METRIC_F32`).
//! bunsen's own preprocessing of the same photo is held to the reference's
//! input: the same size, and the pixels at a tolerance, so a decoder
//! difference never hides in the model check.
//!
//! The checks run in f32: the rows' checkpoints store f32, and a load never
//! narrows them.

/// The family's rows, fixtures and loaders, shared by its checks.
#[macro_use]
mod support;

/// The Video Depth Anything rows, their fixtures and checks.
#[macro_use]
pub mod video;

pub use support::*;

#[cfg(feature = "checkpoints")]
pub mod checks;

#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod models;
