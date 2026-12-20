//! The fixture plan: each row resolved through bunsen, its release file
//! fetched into the cache, written as JSON with the photos for
//! `validation/tools/agpl/gen_ultralytics_sem_fixtures.py`.
//!
//! `cargo run -p segmentation-model-validation --features checkpoints --bin
//! segmentation-fixture-plan [ROW...] > plan.json`; no rows is every row with
//! a fixture ([`ROWS`]), through
//! [`PhotoFixtureLayout::fixture_plan_main`].
//!
//! [`PhotoFixtureLayout::fixture_plan_main`]: validation_support::photos::PhotoFixtureLayout::fixture_plan_main

use segmentation_model_validation::dense_prediction::yolo_sem::{
    FIXTURES,
    ROWS,
    resolve_row,
    weights_cache,
};

fn main() {
    FIXTURES.fixture_plan_main(ROWS, &weights_cache(), resolve_row);
}
