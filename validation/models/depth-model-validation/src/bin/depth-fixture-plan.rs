//! The fixture plan: each row resolved through bunsen, its files fetched into
//! the cache, written as JSON with the photos for its family's generator:
//! `validation/tools/agpl/gen_ultralytics_depth_fixtures.py` (`yolo_depth`)
//! and `validation/tools/gen_depth_anything_fixtures.py` (`depth_anything`).
//! Each generator takes its family's rows.
//!
//! `cargo run -p depth-model-validation --features checkpoints --bin
//! depth-fixture-plan [ROW...] > plan.json`; no rows is every row with a
//! fixture ([`ROWS`]). Each row's entry is its family's
//! [`PhotoFixtureLayout::plan_row`]'s, with its `family`, and its
//! `config.json`'s path where its build has one.
//!
//! [`PhotoFixtureLayout::plan_row`]: validation_support::photos::PhotoFixtureLayout::plan_row

use bunsen::data::builds::CONFIG;
use depth_model_validation::{
    ROWS,
    dense_prediction::{
        depth_anything,
        yolo_depth,
    },
};
use validation_support::{
    photos::{
        plan_photos,
        plan_rows,
    },
    weights_cache,
};

fn main() {
    let cache = weights_cache();
    let rows: Vec<serde_json::Value> = plan_rows(ROWS)
        .iter()
        .map(|row| {
            let mut plan_row = if yolo_depth::ROWS.contains(&row.as_str()) {
                let mut plan_row =
                    yolo_depth::FIXTURES.plan_row(row, &cache, yolo_depth::resolve_row);
                plan_row.entry.insert("family".into(), "yolo_depth".into());
                plan_row
            } else if depth_anything::ROWS.contains(&row.as_str()) {
                let mut plan_row =
                    depth_anything::FIXTURES.plan_row(row, &cache, depth_anything::resolve_row);
                plan_row
                    .entry
                    .insert("family".into(), "depth_anything".into());
                plan_row
            } else {
                panic!("no family has {row}")
            };
            if let Some(config) = plan_row.loaded.get(CONFIG) {
                let path = serde_json::to_value(&config.path).expect("a path");
                plan_row.entry.insert("config".into(), path);
            }
            plan_row.entry.into()
        })
        .collect();
    let plan = serde_json::json!({
        "images": plan_photos(),
        "rows": rows,
    });
    println!("{}", serde_json::to_string_pretty(&plan).expect("a plan"));
}
