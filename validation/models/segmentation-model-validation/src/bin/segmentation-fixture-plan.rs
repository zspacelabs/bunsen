//! The fixture plan: each row resolved through bunsen, its release file
//! fetched into the cache, written as JSON with the photos for
//! `validation/tools/agpl/gen_ultralytics_sem_fixtures.py`.
//!
//! `cargo run -p segmentation-model-validation --features checkpoints --bin
//! segmentation-fixture-plan [ROW...] > plan.json`; no rows is every row with
//! a fixture ([`ROWS`]).

use bunsen::kits::images::support::card::ImageModelCard;
use segmentation_model_validation::{
    PHOTOS,
    ROWS,
    fixture_path,
    input_key,
    inputs_path,
    photo_stem,
    resolve_row,
    weights_cache,
};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rows: Vec<String> = if args.is_empty() {
        ROWS.iter().map(|r| r.to_string()).collect()
    } else {
        args
    };
    let cache = weights_cache();
    let plan_rows: Vec<serde_json::Value> = rows
        .iter()
        .map(|row| {
            let model = resolve_row(row, &cache);
            let loaded = cache
                .load(&model.to_resource_set())
                .unwrap_or_else(|e| panic!("fetch {row}: {e:#}"));
            let card = ImageModelCard::try_from_build(&model, &loaded)
                .unwrap_or_else(|e| panic!("{row}'s card: {e:#}"));
            let key = input_key(&card.transform);
            serde_json::json!({
                "row": row,
                "checkpoint": loaded.try_path("checkpoint").unwrap(),
                "transform": card.transform,
                "input_key": key,
                "inputs": inputs_path(&cache, &key),
                "fixture": fixture_path(row),
            })
        })
        .collect();
    let photos: Vec<serde_json::Value> = PHOTOS
        .iter()
        .map(|photo| {
            serde_json::json!({
                "stem": photo_stem(photo),
                "path": photo.path(),
                "sha256": photo.sha256,
            })
        })
        .collect();
    let plan = serde_json::json!({
        "images": photos,
        "rows": plan_rows,
    });
    println!("{}", serde_json::to_string_pretty(&plan).unwrap());
}
