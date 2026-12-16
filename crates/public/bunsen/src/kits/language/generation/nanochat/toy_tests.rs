//! The toy models against upstream nanochat's own forward.
//!
//! `testdata/nanochat/toy_2025/` and `toy_2026/` each hold a tiny seeded
//! `nanochat.gpt.GPT` of one upstream generation, written as upstream's
//! checkpoint manager writes a checkpoint (`model_000001.pt`,
//! `meta_000001.json`), and its answers in fp32 (`io.safetensors`;
//! `validation/tools/gen_nanochat_toy_fixtures.py`). Each loads through
//! [`load_nanochat_gpt_from_paths`], so the generation's detection, its config
//! and the loader are under test with the model.

use core::ops::Range;

use burn::prelude::*;
use serial_test::serial;

use super::{
    NanoChatGpt,
    interop::nanochat::{
        NanoChatGeneration,
        load_nanochat_gpt_from_paths,
    },
};
use crate::{
    ops::transformers::attention::{
        KVCache,
        KVCacheConfig,
        KVCacheModel,
        testing::{
            DecoderToy,
            assert_decoder_toy,
        },
    },
    support::testing::{
        ToyFixture,
        guarded_performance_device,
        testdata,
    },
};

/// The prefill the cached logits were recorded with; one token per step
/// after it.
const PREFILL: usize = 3;

struct Toy {
    model: NanoChatGpt,
    generation: NanoChatGeneration,
    fixture: ToyFixture,
}

impl Toy {
    fn load(
        generation: &str,
        device: &Device,
    ) -> Self {
        let dir = testdata!("nanochat").join(format!("toy_{generation}"));
        let (model, generation) = load_nanochat_gpt_from_paths(
            &dir.join("meta_000001.json"),
            &dir.join("model_000001.pt"),
            device,
            crate::data::formats::LoadPolicy::min_precision(burn::tensor::FloatDType::F32),
        )
        .expect("load the toy checkpoint");
        Self {
            model,
            generation,
            fixture: ToyFixture::load_io(dir.join("io.safetensors"), device),
        }
    }

    fn io<const D: usize>(
        &self,
        key: &str,
    ) -> Tensor<D> {
        self.fixture.io(key)
    }

    fn ids(&self) -> Tensor<2, Int> {
        self.fixture.ids()
    }
}

/// Upstream's engine: a step is given the token before it, which the
/// prefill's first position has none of.
impl DecoderToy for Toy {
    fn positions(&self) -> usize {
        self.ids().dims()[1]
    }

    fn kv_cache_config(&self) -> KVCacheConfig {
        self.model.kv_cache_config()
    }

    fn logits(
        &self,
        range: Range<usize>,
        mut cache: Option<&mut KVCache>,
    ) -> Tensor<3> {
        let ids = self.ids();
        let prev =
            (range.start > 0).then(|| ids.clone().slice_dim(1, range.start - 1..range.start));
        self.model
            .forward_after(ids.slice_dim(1, range), prev, &mut cache)
    }
}

/// The whole sequence: the head's input and the logits; then through a KV
/// cache, as upstream's engine decodes it: a prefill, then one token per
/// step, each given the token before it.
fn check(toy: &Toy) {
    let hidden = toy.model.hidden_after(toy.ids(), None, &mut None);
    toy.fixture.assert_io("", "hidden", hidden);
    assert_decoder_toy(toy, toy.io("logits"), toy.io("logits_cached"), PREFILL);
}

/// The 2025 toy, unsmeared, is upstream's: its hidden states and its logits,
/// whole and through a KV cache.
#[test]
#[serial]
fn test_toy_2025() {
    let (device, _memory) = guarded_performance_device();
    let toy = Toy::load("2025", &device);
    assert_eq!(toy.generation, NanoChatGeneration::Upstream2025);
    assert!(!toy.model.is_smeared());
    check(&toy);
}

/// The 2026 toy has every 2026 part, a long window shorter than its
/// sequence, and a vocabulary its embedding pads.
#[test]
#[serial]
fn test_toy_2026() {
    let (device, _memory) = guarded_performance_device();
    let toy = Toy::load("2026", &device);
    assert_eq!(toy.generation, NanoChatGeneration::Upstream2026);
    assert!(toy.model.is_smeared());
    check(&toy);
}

/// The load's dtype is the policy's, never the device's default: on the CPU,
/// whose default float is f32, the f32 toy keeps its stored f32 under
/// `as_stored`, and its tensors loaded at bf16 make a bf16 model.
#[test]
#[serial]
fn test_the_load_dtype_is_the_policy_s() {
    use burn::tensor::{
        DType,
        FloatDType,
    };

    use super::interop::nanochat::{
        NanoChatMetaMirror,
        load_nanochat_gpt_tensors,
    };
    use crate::{
        burner::module::ModuleInit,
        data::formats::{
            LoadPolicy,
            read_pytorch_tensors,
        },
        support::testing::cpu_device,
    };

    let device = cpu_device();
    let dir = testdata!("nanochat/toy_2025");
    let (meta, model) = (dir.join("meta_000001.json"), dir.join("model_000001.pt"));
    let (stored, _) =
        load_nanochat_gpt_from_paths(&meta, &model, &device, LoadPolicy::load_as_stored())
            .expect("load the toy as stored");
    assert_eq!(stored.float_dtype(), DType::F32);

    let meta = NanoChatMetaMirror::from_path(&meta).unwrap();
    let tensors = read_pytorch_tensors(&model).unwrap();
    let names: Vec<&str> = tensors.iter().map(|t| t.name.as_str()).collect();
    let config = meta.gpt_config(meta.generation(&names).unwrap());
    let mut half: NanoChatGpt = config.try_init(&device).unwrap();
    load_nanochat_gpt_tensors(&mut half, tensors, FloatDType::BF16).unwrap();
    assert_eq!(half.float_dtype(), DType::BF16);
}

/// A state dict with a tensor the model has no parameter for is refused,
/// the tensor named in a [`TensorKeySetError`](crate::data::formats::TensorKeySetError)
/// as unexpected.
#[test]
#[serial]
fn test_an_extra_tensor_is_refused() {
    use burn::tensor::FloatDType;

    use super::interop::nanochat::{
        NanoChatMetaMirror,
        load_nanochat_gpt_tensors,
    };
    use crate::{
        burner::module::ModuleInit,
        data::formats::{
            TensorKeySetError,
            read_pytorch_tensors,
        },
        errors::testing::{
            ErrorMatcher,
            predicate,
        },
        support::testing::cpu_device,
    };

    let device = cpu_device();
    let dir = testdata!("nanochat/toy_2025");
    let meta = NanoChatMetaMirror::from_path(&dir.join("meta_000001.json")).unwrap();
    let mut tensors = read_pytorch_tensors(&dir.join("model_000001.pt")).unwrap();
    let names: Vec<&str> = tensors.iter().map(|t| t.name.as_str()).collect();
    let config = meta.gpt_config(meta.generation(&names).unwrap());
    let mut extra = tensors[0].clone();
    extra.name = "transformer.extra.weight".to_string();
    tensors.push(extra);

    let mut gpt: NanoChatGpt = config.try_init(&device).unwrap();
    ErrorMatcher::malformed()
        .frame_contains("loading a nanochat state dict")
        .cause(predicate(
            "extra.weight unexpected",
            |e: &TensorKeySetError| e.unexpected == ["extra.weight"] && e.missing.is_empty(),
        ))
        .assert_err(&load_nanochat_gpt_tensors(
            &mut gpt,
            tensors,
            FloatDType::F32,
        ));
}
