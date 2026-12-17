//! The fixture plan: each row resolved through bunsen, its files and the
//! validation shard fetched into the cache, written as JSON for
//! `validation/tools/gen_timm_fixtures.py`.
//!
//! `cargo run -p classification-model-validation --features checkpoints --bin
//! classification-fixture-plan [ROW...] > plan.json`; no rows is every row with
//! a fixture ([`ROWS`]). Each row's entry is its family's
//! [`PhotoFixtureLayout::plan_row`]'s, with timm's architecture and class
//! count.
//!
//! [`PhotoFixtureLayout::plan_row`]: validation_support::photos::PhotoFixtureLayout::plan_row

use bunsen::{
    data::builds::CONFIG,
    kits::images::support::timm::interop::timm_model_config_from_path,
};
use classification_model_validation::{
    IMAGES,
    ROWS,
    fixtures,
    resolve_row,
    validation_shard,
    weights_cache,
};
use validation_support::photos::plan_rows;

fn main() {
    let cache = weights_cache();
    let rows: Vec<serde_json::Value> = plan_rows(ROWS)
        .iter()
        .map(|row| {
            let mut plan_row = fixtures(row).plan_row(row, &cache, resolve_row);
            // timm's own architecture name: a hub repo's config says it; a
            // torchvision row is the timm architecture of its name.
            // A torchvision row has no config: its name is the
            // architecture, its head `ImageNet`-1k's.
            let (architecture, classes) = match plan_row.loaded.get(CONFIG) {
                Some(config) => {
                    let config = timm_model_config_from_path(&config.path)
                        .unwrap_or_else(|e| panic!("{row}'s config: {e:#}"));
                    (config.architecture, config.num_classes)
                }
                None => (row.rsplit('/').next().unwrap().to_string(), 1000),
            };
            plan_row
                .entry
                .insert("architecture".to_string(), architecture.into());
            plan_row.entry.insert("classes".to_string(), classes.into());
            plan_row.entry.into()
        })
        .collect();
    let plan = serde_json::json!({
        "images": IMAGES,
        "shard": validation_shard(&cache),
        "rows": rows,
    });
    println!("{}", serde_json::to_string_pretty(&plan).unwrap());
}
