//! The toy model against `transformers`' own forward.
//!
//! `testdata/mllama/toy.safetensors` holds a tiny seeded
//! `MllamaForConditionalGeneration`'s weights under the Hub checkpoint's
//! names, and its answers, computed in float64
//! (`validation/tools/gen_mllama_toy_fixtures.py`): two prompts, each with one
//! image, 1 x 2 and 2 x 2 tiles of four, prompt 0's after three text tokens
//! that see no tile. The geometry comes from its `config.json` through
//! [`mllama_config_from_path`] (or its vision section, through
//! [`mllama_vision_config`]), and the weights load through
//! the kit's [`TransformersLmKit::load_tensors`] (or
//! [`load_mllama_vision_tensors`]), so the loaders are under test too.

use burn::prelude::*;
use serial_test::serial;

use super::{
    blocks::{
        Mllama,
        MllamaVisionModel,
    },
    interop::transformers::{
        load_mllama_vision_tensors,
        mllama_config_from_path,
        mllama_vision_config,
    },
};
use crate::{
    blocks::transformers::{
        attention::cross_attention::CrossSides,
        decoders::causal::DecoderSideInputs,
        models::language_decoder::LmDecoderOps,
    },
    burner::module::ModuleInit,
    kits::{
        language::generation::mllama::pretrained::MllamaConstructConfig,
        support::{
            pretrained::TransformersLmKit,
            transformers::interop::TransformersConfigJson,
        },
    },
    ops::transformers::attention::KVCacheStorage,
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

/// The toy on `device`, its weights loaded, and the fixture.
fn load_model(device: &Device) -> (Mllama, ToyFixture) {
    let dir = testdata!("mllama");
    let config =
        mllama_config_from_path(&dir.join("toy.config.json")).expect("read the toy config");
    let mut fixture = ToyFixture::load(dir.join("toy.safetensors"), device);
    let mut model: Mllama = config.init(device);
    let applied =
        MllamaConstructConfig::load_tensors(&config, &mut model, fixture.take_weights(), None)
            .expect("load the toy weights");
    assert!(applied.unused.is_empty(), "{:?}", applied.unused);
    (model, fixture)
}

/// The fixture's image tokens and which each text token sees.
fn cross(
    model: &Mllama,
    fixture: &ToyFixture,
) -> CrossSides {
    CrossSides {
        states: Some(model.image_states(
            fixture.io("pixel_values"),
            fixture.int("aspect_ratio_ids"),
            fixture.int("aspect_ratio_mask"),
        )),
        visible: Some(model.cross_visible(fixture.int("cross_attention_mask"))),
    }
}

/// With its images: the projected image tokens, the first cross-attention
/// layer's output, the final hidden states and the logits are
/// `transformers`'; without them (the cross-attention layers skipped), the
/// logits are too.
#[test]
#[serial]
fn test_model_matches_transformers() {
    let (device, _memory) = guarded_performance_device();
    let (model, fixture) = load_model(&device);
    let ids = fixture.int::<2>("input_ids");
    let [b, t] = ids.dims();
    let sides = cross(&model, &fixture);
    let states = sides.states.clone().unwrap();
    let [_, s, d] = states.dims();
    let tokens = model.vision_model.n_tokens;
    fixture.assert_io(
        "mllama",
        "cross_states",
        states.reshape([b * s / tokens, tokens, d]),
    );

    let r_emb = model.language_model.rotary(t, &device);
    let stack = &model.language_model.decoder.stack;
    let x = stack.layers[0].forward(
        model.language_model.embed(ids.clone()),
        r_emb.for_layer(0),
        &mut None,
    );
    let x = stack.layers[1].forward_with_caches(
        x,
        r_emb.for_layer(1),
        &mut None,
        None,
        DecoderSideInputs {
            cross: sides.clone(),
            ..Default::default()
        },
    );
    fixture.assert_io("mllama", "layer1", x);

    let hidden = model.forward_hidden(ids.clone(), &r_emb, None, sides);
    fixture.assert_io("mllama", "hidden", hidden.clone());
    fixture.assert_io("mllama", "logits", model.logits(hidden));

    let text = model.forward_hidden(ids, &r_emb, None, CrossSides::default());
    fixture.assert_io("mllama", "text_logits", model.logits(text));
}

/// A cached decode (the images given at the prefill, their keys and values
/// read from the cache after; each step's own cross-attention row) is the
/// uncached forward.
#[test]
#[serial]
fn test_cached_decode_matches_transformers() {
    let (device, _memory) = guarded_performance_device();
    let (model, fixture) = load_model(&device);
    let ids = fixture.int::<2>("input_ids");
    let [b, t] = ids.dims();
    let sides = cross(&model, &fixture);
    let visible = sides.visible.clone().unwrap();
    let stack = &model.language_model.decoder.stack;
    let mut cache = stack.decode_cache(b, t, KVCacheStorage::Auto, &device);
    let prefill = 5;
    let mut parts = vec![model.forward_hidden(
        ids.clone().slice_dim(1, 0..prefill),
        &cache.rotary,
        Some(&mut cache.cache),
        CrossSides {
            states: sides.states,
            visible: Some(visible.clone().slice_dim(1, 0..prefill)),
        },
    )];
    for pos in prefill..t {
        parts.push(model.forward_hidden(
            ids.clone().slice_dim(1, pos..pos + 1),
            &cache.rotary,
            Some(&mut cache.cache),
            CrossSides {
                states: None,
                visible: Some(visible.clone().slice_dim(1, pos..pos + 1)),
            },
        ));
    }
    fixture.assert_io("cached", "logits", model.logits(Tensor::cat(parts, 1)));
}
