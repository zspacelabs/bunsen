//! The toy language model against upstream's reference.
//!
//! `testdata/zonos3/toy.safetensors` holds upstream's `TINY` language model
//! (2 layers of width 64: a gated `DeltaNet` with the dense `SwiGLU`, then a
//! global attention with a latent mixture of 4 experts) under the `-hf`
//! file's names, and the reference's answers over 72 rows, computed in
//! float64 (`validation/tools/gen_zonos3_toy_fixtures.py`). The geometry comes
//! from `toy.config.json`'s `lm` section, and the weights load through
//! [`load_zonos3_lm_tensors`], so the reader and the loader are under test
//! too.

use burn::{
    prelude::*,
    tensor::Tolerance,
};
use serial_test::serial;

use crate::{
    kits::speech::tts::zonos3::{
        blocks::{
            Zonos3Lm,
            Zonos3LmConfig,
            Zonos3LmMeta,
            Zonos3RowConditioning,
        },
        testing::Zonos3Toy,
    },
    ops::transformers::attention::KVCacheStorage,
    support::testing::{
        ToyFixture,
        assert_io_close_within,
        assert_meta,
        guarded_performance_device,
        performance_device,
        testdata,
    },
};

/// The toy's tolerance: relative `1e-3`, absolute `5e-4`. The reference
/// keeps its routes' scores, its rotary angles, its attention scores, its
/// delta rule and its routing in float32 whatever the model's dtype, so it is
/// float32's, not float64's.
const TOLERANCE: (f32, f32) = (1e-3, 5e-4);

fn close<const D: usize>(
    what: &str,
    actual: Tensor<D>,
    expected: Tensor<D>,
) {
    let (rel, abs) = TOLERANCE;
    assert_io_close_within(what, actual, expected, Tolerance::rel_abs(rel, abs));
}

struct Toy {
    config: Zonos3LmConfig,
    model: Zonos3Lm,
    fixture: ToyFixture,
    device: Device,
}

impl Toy {
    fn load() -> Self {
        Self::load_as(&performance_device(), None)
    }

    /// The toy on `device`, its tensors loaded in `dtype` (`None`: as built).
    fn load_as(
        device: &Device,
        dtype: Option<burn::tensor::FloatDType>,
    ) -> Self {
        let toy = Zonos3Toy::load(testdata!("zonos3"), device);
        let (config, model) = toy.lm(dtype);
        let Zonos3Toy {
            fixture, device, ..
        } = toy;
        Self {
            config,
            model,
            fixture,
            device,
        }
    }

    /// `[1, 72, 11]`.
    fn ids(&self) -> Tensor<3, Int> {
        self.fixture.io::<2>("lm.ids").int().unsqueeze()
    }

    /// Row 0 a speaker row, rows 1-3 the conditions.
    fn rows(&self) -> Zonos3RowConditioning {
        Zonos3RowConditioning {
            speaker: Some((0, self.fixture.io::<1>("lm.speaker_embedding").unsqueeze())),
            conditions: Some((
                1,
                self.fixture
                    .io::<1>("lm.condition_buckets")
                    .int()
                    .unsqueeze(),
            )),
        }
    }

    fn expected<const D: usize>(
        &self,
        key: &str,
    ) -> Tensor<D> {
        self.fixture.io::<D>(key)
    }
}

/// The geometry the toy's `lm` section gives.
/// Under a half load, the routers' choice biases, stored in f32, stay f32;
/// the rest of the model takes the half dtype.
#[test]
#[serial]
fn test_toy_half_load_keeps_choice_biases_f32() {
    use burn::tensor::FloatDType;

    let (device, _memory) = guarded_performance_device();
    let Some(half) = [FloatDType::BF16, FloatDType::F16]
        .into_iter()
        .find(|d| device.supports_dtype(burn::tensor::DType::from(*d)))
    else {
        return;
    };
    let toy = Toy::load_as(&device, Some(half));
    let params = burn::store::ModuleSnapshot::collect(&toy.model, None, None, true);
    let biases: Vec<_> = params
        .iter()
        .filter(|p| p.name.ends_with(".router.choice_bias"))
        .collect();
    assert!(!biases.is_empty(), "the toy has routed layers");
    for bias in biases {
        assert_eq!(bias.dtype, burn::tensor::DType::F32, "{}", bias.name);
    }
    assert_eq!(
        crate::burner::module::module_float_dtype(&toy.model),
        Some(half)
    );
}

/// The toy config loads upstream's `TINY` geometry, its attention on the global
/// period and its routed layers reading five sources.
#[test]
#[serial]
fn test_toy_config() {
    let (_device, _memory) = guarded_performance_device();
    let toy = Toy::load();
    let c = &toy.config;
    // Upstream's `TINY`: `toy.config.json`'s `lm` section, written by
    // `validation/tools/gen_zonos3_toy_fixtures.py`.
    assert_eq!((c.d_model, c.n_layers, c.global_period), (64, 2, 2));
    assert_eq!((c.n_codebooks, c.audio_vocab(), c.text_rows), (10, 18, 21));
    assert_eq!((c.gdn_heads, c.gdn_head_dim), (2, 16));
    assert_eq!((c.n_experts, c.top_k, c.moe_latent), (4, 2, 32));
    assert!(!c.layer_attends(0) && c.layer_attends(1));
    assert_eq!(
        toy.model.decoder.stack.routes.as_ref().unwrap().n_sources(),
        5
    );
}

/// The toy's config and model answer the meta alike.
#[test]
#[serial]
fn test_toy_meta() {
    let (_device, _memory) = guarded_performance_device();
    let toy = Toy::load();
    assert_meta!([toy.config, toy.model] => {
        d_model: 64,
        n_layers: 2,
        n_codebooks: 10,
        codebook_size: 16,
        text_rows: 21,
    });
    assert_meta!([toy.config, toy.model] agree => speaker_dim, audio_vocab, eoa_id, audio_pad_id);
}

/// Every stage of a full pass: the summed and the conditioned embeddings,
/// the bank (the normalized embedding, then each sublayer's output), the
/// final norm and the soft-capped logits.
#[test]
#[serial]
fn test_toy_stages() {
    let (_device, _memory) = guarded_performance_device();
    let toy = Toy::load();
    let (logits, trace) = toy.model.forward_traced(toy.ids(), &toy.rows(), None);
    let one = |t: Tensor<3>| t.squeeze_dim::<2>(0);
    close("emb_sum", one(trace.emb_sum), toy.expected("lm.emb_sum"));
    close("emb_cond", one(trace.emb_cond), toy.expected("lm.emb_cond"));
    close(
        "emb_norm",
        one(trace.bank[0].clone()),
        toy.expected("lm.emb_norm"),
    );
    for l in 0..toy.config.n_layers {
        close(
            &format!("attn_out_{l}"),
            one(trace.bank[2 * l + 1].clone()),
            toy.expected(&format!("lm.attn_out_{l}")),
        );
        close(
            &format!("ffn_out_{l}"),
            one(trace.bank[2 * l + 2].clone()),
            toy.expected(&format!("lm.ffn_out_{l}")),
        );
    }
    close("out_norm", one(trace.hidden), toy.expected("lm.out_norm"));
    close(
        "logits",
        logits.squeeze_dim::<3>(0),
        toy.expected("lm.logits"),
    );
}

/// A chunked prefill and a decode a row at a time, through a decode cache,
/// give the reference's logits for the rows they run.
#[test]
#[serial]
fn test_toy_cached() {
    let (_device, _memory) = guarded_performance_device();
    let toy = Toy::load();
    let ids = toy.ids();
    let rows = toy.rows();
    let n = ids.dims()[1];

    let mut cache = toy
        .model
        .decode_cache(1, n, KVCacheStorage::Auto, &toy.device);
    let _ = toy
        .model
        .forward(ids.clone().slice(s![.., 0..40]), &rows, Some(&mut cache));
    let chunk = toy
        .model
        .forward(ids.clone().slice(s![.., 40..n]), &rows, Some(&mut cache));
    close(
        "chunked_logits",
        chunk.squeeze_dim::<3>(0),
        toy.expected("lm.chunked_logits"),
    );

    let mut cache = toy
        .model
        .decode_cache(1, n, KVCacheStorage::Auto, &toy.device);
    let _ = toy
        .model
        .forward(ids.clone().slice(s![.., 0..64]), &rows, Some(&mut cache));
    let steps: Vec<_> = (64..n)
        .map(|r| {
            toy.model
                .forward(ids.clone().slice(s![.., r..r + 1]), &rows, Some(&mut cache))
        })
        .collect();
    close(
        "decode_logits",
        Tensor::cat(steps, 1).squeeze_dim::<3>(0),
        toy.expected("lm.decode_logits"),
    );
}
