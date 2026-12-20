//! The fixture plan: each row resolved through bunsen, its release file
//! fetched into the cache, written as JSON with the photos for
//! `validation/tools/agpl/gen_ultralytics_det_fixtures.py`.
//!
//! `cargo run -p detection-model-validation --features checkpoints --bin
//! detection-fixture-plan [ROW...] > plan.json`; no rows is every row with a
//! fixture ([`ROWS`]), through
//! [`PhotoFixtureLayout::fixture_plan_main`].
//!
//! [`PhotoFixtureLayout::fixture_plan_main`]: validation_support::photos::PhotoFixtureLayout::fixture_plan_main

use detection_model_validation::dense_prediction::yolo_det::{
    FIXTURES,
    ROWS,
    resolve_row,
    weights_cache,
};

fn main() {
    FIXTURES.fixture_plan_main(ROWS, &weights_cache(), resolve_row);
}
