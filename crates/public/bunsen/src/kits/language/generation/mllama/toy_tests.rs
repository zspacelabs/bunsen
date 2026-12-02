//! The toy model against `transformers`' own forward.
//!
//! `testdata/mllama/toy.safetensors` holds a tiny seeded
//! `MllamaForConditionalGeneration`'s weights under the Hub checkpoint's
//! names, and its answers, computed in float64
//! (`tools/gen_mllama_toy_fixtures.py`): two prompts, each with one image,
//! 1 x 2 and 2 x 2 tiles of four. The geometry comes from its `config.json`
//! through [`mllama_vision_config`], and the weights load through
//! [`load_mllama_vision_tensors`], so the loader is under test too.

use burn::prelude::*;
use serial_test::serial;

use super::{
    blocks::MllamaVisionModel,
    interop::transformers::{
        load_mllama_vision_tensors,
        mllama_vision_config,
    },
};
use crate::{
    burner::module::ModuleInit,
    kits::support::transformers::interop::TransformersConfigJson,
    support::testing::{
        ToyFixture,
        guarded_performance_device,
        testdata,
    },
};

/// The toy's vision encoder on `device`, its weights loaded, and the
/// fixture.
fn load_vision(device: &Device) -> (MllamaVisionModel, ToyFixture) {
    let dir = testdata!("mllama");
    let json = std::fs::read_to_string(dir.join("toy.config.json")).expect("read the toy config");
    let config = mllama_vision_config(
        &TransformersConfigJson::parse(&json)
            .and_then(|t| t.section("vision_config"))
            .expect("the vision config"),
    )
    .expect("convert the vision config");
    let mut fixture = ToyFixture::load(dir.join("toy.safetensors"), device);
    let mut model: MllamaVisionModel = config.init(device);
    let applied = load_mllama_vision_tensors(&mut model, fixture.take_weights(), None)
        .expect("load the toy weights");
    // The text model's and the projector's tensors are not the encoder's.
    assert!(
        applied
            .unused
            .iter()
            .all(|n| !n.starts_with("vision_model.")),
        "{:?}",
        applied.unused
    );
    assert!(
        applied.applied.iter().any(|p| p.ends_with("mlp.gate")),
        "the global layers' gates load"
    );
    (model, fixture)
}

/// The vision encoder's output, every tile's tokens' features (padding tiles
/// too), is `transformers`'.
#[test]
#[serial]
fn test_vision_matches_transformers() {
    let (device, _memory) = guarded_performance_device();
    let (model, fixture) = load_vision(&device);
    let y = model.forward(
        fixture.io("pixel_values"),
        fixture.int("aspect_ratio_ids"),
        fixture.int("aspect_ratio_mask"),
    );
    fixture.assert_io("vision", "vision", y);
}
