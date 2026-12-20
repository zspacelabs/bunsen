//! The fixture plan: each row resolved through bunsen, its files fetched into
//! the cache, written as JSON with the photos and the clip for its rows'
//! generator: `validation/tools/agpl/gen_ultralytics_depth_fixtures.py`
//! (`yolo_depth`), `validation/tools/gen_depth_anything_fixtures.py`
//! (`depth_anything`) and `validation/tools/gen_vda_fixtures.py`
//! (`video_depth_anything`: the `depth_anything` family's Video Depth
//! Anything rows). Each generator takes its own rows.
//!
//! `cargo run -p depth-model-validation --features checkpoints --bin
//! depth-fixture-plan [ROW...] > plan.json`; no rows is every row with a
//! fixture ([`ROWS`]). Each row's entry is its rows'
//! [`PhotoFixtureLayout::plan_row`]'s, with its `family`, and its
//! `config.json`'s path where its build has one; a Video Depth Anything row's
//! also its geometry (the build's stated `DepthAnythingContractConfig`), the
//! directory its generator extracts the clip's frames into, and its stream
//! fixture's path.
//!
//! [`PhotoFixtureLayout::plan_row`]: validation_support::photos::PhotoFixtureLayout::plan_row

use bunsen::{
    data::builds::CONFIG,
    kits::images::depth::depth_anything::pretrained::DepthAnythingConstructConfig,
};
use depth_model_validation::{
    ROWS,
    dense_prediction::{
        depth_anything::{
            self,
            video,
        },
        yolo_depth,
    },
};
use validation_support::{
    photos::{
        CLIP,
        plan_clip,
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
            } else if video::ROWS.contains(&row.as_str()) {
                let mut plan_row =
                    video::FIXTURES.plan_row(row, &cache, depth_anything::resolve_row);
                let build = depth_anything::resolve_row(row, &cache);
                let geometry = DepthAnythingConstructConfig::new()
                    .config_for(&build, None)
                    .unwrap_or_else(|e| panic!("{row}'s geometry: {e:#}"));
                let entry = &mut plan_row.entry;
                entry.insert("family".into(), "video_depth_anything".into());
                entry.insert(
                    "geometry".into(),
                    serde_json::to_value(&geometry).expect("a geometry"),
                );
                entry.insert(
                    "frames_dir".into(),
                    serde_json::to_value(video::FIXTURES.frames_dir(&cache, &CLIP))
                        .expect("a path"),
                );
                entry.insert(
                    "stream_fixture".into(),
                    serde_json::to_value(video::STREAM_FIXTURES.fixture_path(row)).expect("a path"),
                );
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
        "clip": plan_clip(&CLIP),
        "rows": rows,
    });
    println!("{}", serde_json::to_string_pretty(&plan).expect("a plan"));
}
