//! The Llama, Qwen3 and `OLMoE` contracts, each mapped onto
//! [`AttentionLmContractConfig`] field by field, build the same model.
//!
//! Over every committed `config.json` of the three layouts
//! (`testdata/llama/`, `testdata/qwen3/`, the `OLMoE` toys in
//! `testdata/olmo/`), read through each layout's own reader, the layout's
//! contract and its mapping lower to the same [`LmDecoderStructureConfig`]
//! (as JSON). The one declared inert difference is the width of an `OLMoE`'s
//! QK-norm config, which the attention sizes to its placement's width
//! whatever the config says. A uniform stack and a patterned one lower to
//! the same layer list, so the stack's shape is not compared.
//!
//! Each toy checkpoint, loaded by its layout's loader and loaded into the
//! model the mapping builds under the same rekey, gives bit-identical logits
//! (feature `store`).

use std::path::{
    Path,
    PathBuf,
};

use super::*;
use crate::{
    blocks::transformers::{
        attention::csa::QkNormPlacement,
        embedding::{
            RopeScaling,
            RotaryDirection,
        },
        mixers::TokenMixerConfig,
        models::language_decoder::{
            LmContractMeta,
            LmDecoderStructureConfig,
            LmDecoderVariantConfig,
            LmSparseMoeConfig,
        },
    },
    burner::{
        module::ToStructureConfig,
        tensor::Widening,
    },
    kits::language::generation::{
        llama::{
            LlamaContractConfig,
            interop::transformers::llama_config_from_path,
        },
        olmo::{
            OlmoeContractConfig,
            interop::transformers::olmoe_config_from_path,
        },
        qwen3::{
            Qwen3ContractConfig,
            interop::transformers::qwen3_config_from_path,
        },
    },
    support::testing::{
        assert_config_eq,
        testdata,
    },
};

/// Llama's contract as the union: every field as it is, no QK-norm, no
/// experts.
fn from_llama(c: &LlamaContractConfig) -> AttentionLmContractConfig {
    let LlamaContractConfig {
        n_vocab,
        d_model,
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        d_ff,
        rms_eps,
        rope_theta,
        rope_scaling,
        tied_head,
        softmax_widening,
        logits_dtype,
        rotary_direction,
        kv_cache_pre_size,
    } = c;
    AttentionLmContractConfig::new(
        *n_vocab,
        *d_model,
        *n_layers,
        *n_heads,
        *n_kv_heads,
        *head_dim,
        *d_ff,
    )
    .with_rms_eps(*rms_eps)
    .with_rope_theta(*rope_theta)
    .with_rope_scaling(*rope_scaling)
    .with_tied_head(*tied_head)
    .with_qk_norm(None)
    .with_moe(None)
    .with_softmax_widening(*softmax_widening)
    .with_logits_dtype(*logits_dtype)
    .with_rotary_direction(*rotary_direction)
    .with_kv_cache_pre_size(*kv_cache_pre_size)
}

/// Qwen3's contract as the union: every field as it is, its QK-norm
/// placement always on.
fn from_qwen3(c: &Qwen3ContractConfig) -> AttentionLmContractConfig {
    let Qwen3ContractConfig {
        n_vocab,
        d_model,
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        d_ff,
        rms_eps,
        rope_theta,
        rope_scaling,
        tied_head,
        moe,
        sparse_step,
        dense_layers,
        softmax_widening,
        logits_dtype,
        rotary_direction,
        qk_norm_placement,
        qk_norm_eps,
        kv_cache_pre_size,
    } = c;
    AttentionLmContractConfig::new(
        *n_vocab,
        *d_model,
        *n_layers,
        *n_heads,
        *n_kv_heads,
        *head_dim,
        *d_ff,
    )
    .with_rms_eps(*rms_eps)
    .with_rope_theta(*rope_theta)
    .with_rope_scaling(*rope_scaling)
    .with_tied_head(*tied_head)
    .with_qk_norm(Some(*qk_norm_placement))
    .with_qk_norm_eps(*qk_norm_eps)
    .with_moe(moe.clone())
    .with_sparse_step(*sparse_step)
    .with_dense_layers(dense_layers.clone())
    .with_softmax_widening(*softmax_widening)
    .with_logits_dtype(*logits_dtype)
    .with_rotary_direction(*rotary_direction)
    .with_kv_cache_pre_size(*kv_cache_pre_size)
}

/// `OLMoE`'s contract as the union: every field as it is, its QK-norm
/// placement always on at [`rms_eps`](OlmoeContractConfig::rms_eps), its
/// experts in every layer (a step of 1, no dense layers), unscaled.
fn from_olmoe(c: &OlmoeContractConfig) -> AttentionLmContractConfig {
    let OlmoeContractConfig {
        n_vocab,
        d_model,
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        d_ff,
        moe,
        rms_eps,
        rope_theta,
        rotary_direction,
        qk_norm_placement,
        tied_head,
        softmax_widening,
        logits_dtype,
        kv_cache_pre_size,
    } = c;
    AttentionLmContractConfig::new(
        *n_vocab,
        *d_model,
        *n_layers,
        *n_heads,
        *n_kv_heads,
        *head_dim,
        *d_ff,
    )
    .with_rms_eps(*rms_eps)
    .with_rope_theta(*rope_theta)
    .with_rope_scaling(RopeScaling::None)
    .with_tied_head(*tied_head)
    .with_qk_norm(Some(*qk_norm_placement))
    .with_qk_norm_eps(None)
    .with_moe(moe.clone())
    .with_sparse_step(1)
    .with_dense_layers(Vec::new())
    .with_softmax_widening(*softmax_widening)
    .with_logits_dtype(*logits_dtype)
    .with_rotary_direction(*rotary_direction)
    .with_kv_cache_pre_size(*kv_cache_pre_size)
}

/// The structure a contract lowers to, through its
/// [`LmDecoderVariantConfig`].
fn structure<C>(config: &C) -> LmDecoderStructureConfig
where
    C: ToStructureConfig<Structure = LmDecoderVariantConfig>,
{
    config.to_structure().to_structure()
}

/// `structure`, every QK-norm config at burn's lazy width: the attention
/// sizes its QK-norms to their placement's width, whatever the config says.
fn without_qk_norm_widths(mut structure: LmDecoderStructureConfig) -> LmDecoderStructureConfig {
    for layer in &mut structure.decoder.stack.layers {
        if let TokenMixerConfig::Attention(attn) = &mut layer.attn {
            attn.norm = attn.norm.take().map(|norm| norm.with_num_features(0));
        }
    }
    structure
}

/// The `config.json`s under `testdata/{dir}` whose names start with
/// `prefix`, `count` of them, sorted.
fn configs(
    dir: &str,
    prefix: &str,
    count: usize,
) -> Vec<PathBuf> {
    let dir = testdata!(dir);
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with(prefix) && name.ends_with(".config.json"))
        })
        .collect();
    paths.sort();
    assert_eq!(paths.len(), count, "{}: {paths:?}", dir.display());
    paths
}

/// The label of a config's failures: its file name.
fn label(path: &Path) -> String {
    path.file_name().unwrap().to_string_lossy().into_owned()
}

/// Every committed Llama `config.json` (14 checkpoints, 3 toys): the Llama
/// contract and its mapping lower to the same structure.
#[test]
fn test_llama_configs_lower_alike() {
    for path in configs("llama", "", 17) {
        let old = llama_config_from_path(&path).unwrap_or_else(|e| panic!("{e:#}"));
        assert_config_eq(
            &label(&path),
            &structure(&from_llama(&old)),
            &structure(&old),
        );
    }
}

/// Every committed Qwen3 `config.json` (21 checkpoints, 4 toys): the Qwen3
/// contract and its mapping lower to the same structure.
#[test]
fn test_qwen3_configs_lower_alike() {
    for path in configs("qwen3", "", 25) {
        let old = qwen3_config_from_path(&path).unwrap_or_else(|e| panic!("{e:#}"));
        assert_config_eq(
            &label(&path),
            &structure(&from_qwen3(&old)),
            &structure(&old),
        );
    }
}

/// Every committed `OLMoE` `config.json` (2 toys), with and without its
/// experts: the `OLMoE` contract and its mapping lower to the same
/// structure, but the QK-norm configs' widths.
#[test]
fn test_olmoe_configs_lower_alike() {
    for path in configs("olmo", "olmoe_", 2) {
        let old = olmoe_config_from_path(&path).unwrap_or_else(|e| panic!("{e:#}"));
        assert!(old.moe.is_some(), "{}: experts", label(&path));
        for old in [old.clone(), old.with_moe(None)] {
            assert_config_eq(
                &format!("{} (experts: {})", label(&path), old.moe.is_some()),
                &without_qk_norm_widths(structure(&from_olmoe(&old))),
                &without_qk_norm_widths(structure(&old)),
            );
        }
    }
}

/// A non-default contract of each layout, every field off its default where
/// the layout has it: the contract and its mapping lower to the same
/// structure.
#[test]
fn test_non_default_contracts_lower_alike() {
    let llama = LlamaContractConfig::new(40, 12, 2, 3, 1, 6, 20)
        .with_rms_eps(1e-5)
        .with_rope_theta(500.0)
        .with_rope_scaling(RopeScaling::NtkByParts {
            factor: 8.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_context: 64,
        })
        .with_tied_head(true)
        .with_softmax_widening(Widening::NONE)
        .with_logits_dtype(None)
        .with_rotary_direction(RotaryDirection::Reverse)
        .with_kv_cache_pre_size(64);
    assert_config_eq("llama", &structure(&from_llama(&llama)), &structure(&llama));

    let qwen3 = Qwen3ContractConfig::new(40, 12, 4, 3, 1, 6, 20)
        .with_rms_eps(1e-5)
        .with_rope_theta(500.0)
        .with_rope_scaling(RopeScaling::yarn(4.0, 64))
        .with_tied_head(false)
        .with_moe(Some(LmSparseMoeConfig::new(4, 2, 8)))
        .with_sparse_step(2)
        .with_dense_layers(vec![3])
        .with_softmax_widening(Widening::NONE)
        .with_logits_dtype(None)
        .with_rotary_direction(RotaryDirection::Reverse)
        .with_qk_norm_placement(QkNormPlacement::AfterRope)
        .with_qk_norm_eps(Some(1e-3))
        .with_kv_cache_pre_size(64);
    assert_config_eq("qwen3", &structure(&from_qwen3(&qwen3)), &structure(&qwen3));

    let olmoe = OlmoeContractConfig::new(40, 16, 3, 4, 2, 6, 24)
        .with_moe(Some(LmSparseMoeConfig::new(8, 3, 10)))
        .with_rms_eps(1e-6)
        .with_rope_theta(500.0)
        .with_rotary_direction(RotaryDirection::Reverse)
        .with_qk_norm_placement(QkNormPlacement::BeforeRope)
        .with_tied_head(true)
        .with_softmax_widening(Widening::NONE)
        .with_logits_dtype(None)
        .with_kv_cache_pre_size(64);
    assert_config_eq(
        "olmoe",
        &without_qk_norm_widths(structure(&from_olmoe(&olmoe))),
        &without_qk_norm_widths(structure(&olmoe)),
    );
}

/// Each toy checkpoint, loaded by its layout's loader and into the model the
/// mapping builds under the same rekey, gives bit-identical logits.
#[cfg(feature = "store")]
mod logits {
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::transformers::models::language_decoder::{
            LmDecoderModel,
            LmKvForwardHidden,
            testing::LmToy,
        },
        burner::module::ModuleInit,
        kits::{
            language::generation::{
                llama::pretrained::LlamaConstructConfig,
                olmo::pretrained::OlmoeConstructConfig,
                qwen3::pretrained::Qwen3ConstructConfig,
            },
            support::{
                pretrained::{
                    TransformersLmDecoderKit,
                    TransformersLmKit,
                },
                transformers::interop::config_from_path,
            },
        },
        support::testing::{
            ToyFixture,
            cpu_device,
        },
    };

    /// The kit `K`'s toy `name` under `testdata/{dir}`, loaded by the kit,
    /// and loaded into the model `map` builds of its contract under the kit's
    /// rekey: both models' logits over the toy's ids are bit-identical.
    fn assert_same_logits<K>(
        dir: &str,
        name: &str,
        map: fn(&<K as TransformersLmDecoderKit>::Config) -> AttentionLmContractConfig,
    ) where
        K: TransformersLmDecoderKit,
        <K as TransformersLmDecoderKit>::Config:
            LmContractMeta + ToStructureConfig<Structure = LmDecoderVariantConfig>,
    {
        let device = cpu_device();
        let dir = testdata!(dir);
        let toy = LmToy::load::<K>(&dir, name, &device);
        let old = config_from_path(
            &dir.join(format!("{name}.config.json")),
            <K as TransformersLmDecoderKit>::config,
        )
        .unwrap_or_else(|e| panic!("{name}: {e:#}"));
        let mut model: LmDecoderModel = map(&old).init(&device);
        let mut fixture = ToyFixture::load(dir.join(format!("{name}.safetensors")), &device);
        K::load_tensors(&old, &mut model, fixture.take_weights(), None)
            .unwrap_or_else(|e| panic!("{name}: {e:#}"));
        let logits = |model: &LmDecoderModel| {
            let embeds = model.embed(toy.ids());
            let r_emb = model.rotary(embeds.dims()[1], &device);
            model
                .logits(model.forward_hidden(embeds, &r_emb, None))
                .into_data()
        };
        assert_eq!(logits(&model), logits(&toy.model), "{name}");
    }

    /// The Llama toys.
    #[test]
    #[serial]
    fn test_llama_toys() {
        for name in ["toy", "toy_llama3", "toy_yarn"] {
            assert_same_logits::<LlamaConstructConfig>("llama", name, from_llama);
        }
    }

    /// The Qwen3 toys.
    #[test]
    #[serial]
    fn test_qwen3_toys() {
        for name in ["toy", "toy_moe", "toy_moe_unnormalized", "toy_untied"] {
            assert_same_logits::<Qwen3ConstructConfig>("qwen3", name, from_qwen3);
        }
    }

    /// The `OLMoE` toys.
    #[test]
    #[serial]
    fn test_olmoe_toys() {
        for name in ["olmoe_toy", "olmoe_toy_gqa"] {
            assert_same_logits::<OlmoeConstructConfig>("olmo", name, from_olmoe);
        }
    }
}
