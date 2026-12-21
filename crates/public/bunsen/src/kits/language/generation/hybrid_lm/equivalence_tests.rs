//! The Qwen3.5 and Olmicro contracts, each mapped onto
//! [`HybridLmContractConfig`] field by field, build the same model.
//!
//! Over every committed `config.json` of the two layouts (the Qwen3.5 toys
//! in `testdata/qwen3_5/`, dense and with experts; the Olmicro toys in
//! `testdata/olmo/`), read through each layout's own reader, the layout's
//! contract and its mapping lower to the same [`LmDecoderStructureConfig`]
//! (as JSON), whole and cut to their first layers, with no declared
//! difference: both contracts size every norm alike, and the mapping states
//! Olmicro's QK-norm placement as the attention's default, which its
//! contract leaves.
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
        attention::csa::{
            AttentionOutputGate,
            QkNormPlacement,
        },
        embedding::RotaryDirection,
        mixers::HybridMixerKind,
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
        olmo::{
            OlmicroContractConfig,
            interop::transformers::olmicro_config_from_path,
        },
        qwen3_5::{
            Qwen3_5ContractConfig,
            interop::transformers::qwen3_5_config_from_path,
        },
    },
    support::testing::{
        assert_config_eq,
        testdata,
    },
};

/// Qwen3.5's contract as the union: every field as it is, and none of
/// Olmicro's policy (the write strength unscaled, the gated norm at
/// `rms_eps`, a plain embedding, no peri-norms).
fn from_qwen3_5(c: &Qwen3_5ContractConfig) -> HybridLmContractConfig {
    let Qwen3_5ContractConfig {
        n_vocab,
        d_model,
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        d_ff,
        linear_key_heads,
        linear_value_heads,
        linear_key_dim,
        linear_value_dim,
        linear_conv_kernel,
        rms_eps,
        rope_theta,
        partial_rotary_factor,
        attn_output_gate,
        layer_kinds,
        full_attention_interval,
        zero_centered_norms,
        rotary_direction,
        qk_norm_placement,
        tied_head,
        softmax_widening,
        logits_dtype,
        moe,
        kv_cache_pre_size,
    } = c;
    HybridLmContractConfig::new(
        *n_vocab,
        *d_model,
        *n_layers,
        *n_heads,
        *n_kv_heads,
        *head_dim,
        *d_ff,
        *linear_key_heads,
        *linear_value_heads,
        *linear_key_dim,
        *linear_value_dim,
    )
    .with_linear_conv_kernel(*linear_conv_kernel)
    .with_beta_scale(1.0)
    .with_linear_norm_eps(None)
    .with_rms_eps(*rms_eps)
    .with_embed_scale(None)
    .with_embed_norm_eps(None)
    .with_rope_theta(*rope_theta)
    .with_partial_rotary_factor(*partial_rotary_factor)
    .with_attn_output_gate(*attn_output_gate)
    .with_layer_kinds(layer_kinds.clone())
    .with_full_attention_interval(*full_attention_interval)
    .with_zero_centered_norms(*zero_centered_norms)
    .with_rotary_direction(*rotary_direction)
    .with_qk_norm_placement(*qk_norm_placement)
    .with_post_norms(false)
    .with_tied_head(*tied_head)
    .with_softmax_widening(*softmax_widening)
    .with_logits_dtype(*logits_dtype)
    .with_moe(moe.clone())
    .with_kv_cache_pre_size(*kv_cache_pre_size)
}

/// Olmicro's contract as the union: every field as it is; its layer kinds
/// stated ([`OlmicroContractConfig::kinds`]); its embedding scale resolved
/// ([`OlmicroContractConfig::applied_embed_scale`]); no rotation (`NoPE`,
/// a factor of 0, so the rotary's base and direction are unused); the
/// attention's default QK-norm placement, after the rotary embedding,
/// which rotates nothing; peri-norms; gains as stored; no experts.
fn from_olmicro(c: &OlmicroContractConfig) -> HybridLmContractConfig {
    let OlmicroContractConfig {
        n_vocab,
        d_model,
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        d_ff,
        linear_key_heads,
        linear_value_heads,
        linear_key_dim,
        linear_value_dim,
        linear_conv_kernel,
        beta_scale,
        linear_norm_eps,
        rms_eps,
        embed_scale: _,
        embed_norm_eps,
        attn_output_gate,
        layer_kinds: _,
        tied_head,
        softmax_widening,
        logits_dtype,
        kv_cache_pre_size,
    } = c;
    HybridLmContractConfig::new(
        *n_vocab,
        *d_model,
        *n_layers,
        *n_heads,
        *n_kv_heads,
        *head_dim,
        *d_ff,
        *linear_key_heads,
        *linear_value_heads,
        *linear_key_dim,
        *linear_value_dim,
    )
    .with_linear_conv_kernel(*linear_conv_kernel)
    .with_beta_scale(*beta_scale)
    .with_linear_norm_eps(Some(*linear_norm_eps))
    .with_rms_eps(*rms_eps)
    .with_embed_scale(Some(c.applied_embed_scale()))
    .with_embed_norm_eps(Some(*embed_norm_eps))
    .with_partial_rotary_factor(0.0)
    .with_attn_output_gate(*attn_output_gate)
    .with_layer_kinds(c.kinds())
    .with_zero_centered_norms(false)
    .with_qk_norm_placement(QkNormPlacement::AfterRope)
    .with_post_norms(true)
    .with_tied_head(*tied_head)
    .with_softmax_widening(*softmax_widening)
    .with_logits_dtype(*logits_dtype)
    .with_moe(None)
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

/// `old` and its mapping `map` lower to the same structure, whole and cut
/// to each count of first layers.
fn assert_lower_alike<C>(
    what: &str,
    old: &C,
    map: fn(&C) -> HybridLmContractConfig,
) where
    C: LmContractMeta + Clone + ToStructureConfig<Structure = LmDecoderVariantConfig>,
{
    assert_config_eq(what, &structure(&map(old)), &structure(old));
    for n in 1..old.n_layers() {
        let cut = old.clone().first_layers(n);
        assert_config_eq(
            &format!("{what}, first {n} layers"),
            &structure(&map(&cut)),
            &structure(&cut),
        );
        assert_config_eq(
            &format!("{what}, first {n} layers of the mapping"),
            &structure(&map(old).first_layers(n)),
            &structure(&cut),
        );
    }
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

/// Every committed Qwen3.5 `config.json` (4 toys, 2 with experts): the
/// Qwen3.5 contract and its mapping lower to the same structure.
#[test]
fn test_qwen3_5_configs_lower_alike() {
    for path in configs("qwen3_5", "", 4) {
        let old = qwen3_5_config_from_path(&path).unwrap_or_else(|e| panic!("{e:#}"));
        assert_lower_alike(&label(&path), &old, from_qwen3_5);
    }
}

/// Every committed Olmicro `config.json` (2 toys), as read and with its
/// layer kinds and embedding scale left to the contract's defaults: the
/// Olmicro contract and its mapping lower to the same structure.
#[test]
fn test_olmicro_configs_lower_alike() {
    for path in configs("olmo", "olmicro_", 2) {
        let old = olmicro_config_from_path(&path).unwrap_or_else(|e| panic!("{e:#}"));
        assert!(
            !old.layer_kinds.is_empty(),
            "{}: stated kinds",
            label(&path)
        );
        let defaulted = old
            .clone()
            .with_layer_kinds(Vec::new())
            .with_embed_scale(None);
        for (what, old) in [("as read", old), ("defaulted", defaulted)] {
            assert_lower_alike(&format!("{} ({what})", label(&path)), &old, from_olmicro);
        }
    }
}

/// A non-default contract of each layout, every field off its default:
/// the contract and its mapping lower to the same structure.
#[test]
fn test_non_default_contracts_lower_alike() {
    use HybridMixerKind::{
        Full as F,
        Linear as L,
    };
    let qwen3_5 = Qwen3_5ContractConfig::new(40, 16, 6, 4, 2, 8, 24, 2, 4, 4, 3)
        .with_linear_conv_kernel(3)
        .with_rms_eps(1e-5)
        .with_rope_theta(500.0)
        .with_partial_rotary_factor(0.5)
        .with_attn_output_gate(None)
        .with_layer_kinds(vec![L, F, L, L, F, F])
        .with_full_attention_interval(3)
        .with_zero_centered_norms(false)
        .with_rotary_direction(RotaryDirection::Reverse)
        .with_qk_norm_placement(QkNormPlacement::AfterRope)
        .with_tied_head(true)
        .with_softmax_widening(Widening::NONE)
        .with_logits_dtype(None)
        .with_moe(Some(
            LmSparseMoeConfig::new(4, 2, 8)
                .with_norm_top_k(true)
                .with_d_shared(Some(12)),
        ))
        .with_kv_cache_pre_size(64);
    assert_lower_alike("qwen3_5", &qwen3_5, from_qwen3_5);
    assert_lower_alike(
        "qwen3_5, by interval",
        &qwen3_5.clone().with_layer_kinds(Vec::new()),
        from_qwen3_5,
    );

    let olmicro = OlmicroContractConfig::new(40, 16, 6, 4, 2, 8, 24, 2, 4, 4, 6)
        .with_linear_conv_kernel(3)
        .with_beta_scale(1.0)
        .with_linear_norm_eps(1e-4)
        .with_rms_eps(1e-5)
        .with_embed_scale(Some(3.0))
        .with_embed_norm_eps(1e-3)
        .with_attn_output_gate(Some(AttentionOutputGate::Elementwise))
        .with_layer_kinds(vec![F, L, F, L, L, F])
        .with_tied_head(true)
        .with_softmax_widening(Widening::NONE)
        .with_logits_dtype(None)
        .with_kv_cache_pre_size(64);
    assert_lower_alike("olmicro", &olmicro, from_olmicro);
    assert_lower_alike(
        "olmicro, ungated, by its default kinds, scaled by √d_model",
        &olmicro
            .clone()
            .with_attn_output_gate(None)
            .with_layer_kinds(Vec::new())
            .with_embed_scale(None),
        from_olmicro,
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
                olmo::pretrained::OlmicroConstructConfig,
                qwen3_5::pretrained::Qwen3_5ConstructConfig,
            },
            support::{
                pretrained::{
                    TransformersLmDecoderKit,
                    TransformersLmKit,
                    testing::LmToyLoadOptions,
                },
                transformers::interop::config_from_path,
            },
        },
        support::testing::{
            ToyFixture,
            cpu_device,
        },
    };

    /// The kit `K`'s toy `name` under `testdata/{dir}`, loaded by the kit
    /// (with `options`), and loaded into the model `map` builds of its
    /// contract under the kit's rekey: both models' logits over the toy's ids
    /// are bit-identical.
    fn assert_same_logits<K>(
        dir: &str,
        name: &str,
        options: &LmToyLoadOptions,
        map: fn(&<K as TransformersLmDecoderKit>::Config) -> HybridLmContractConfig,
    ) where
        K: TransformersLmDecoderKit,
        <K as TransformersLmDecoderKit>::Config:
            LmContractMeta + ToStructureConfig<Structure = LmDecoderVariantConfig>,
    {
        let device = cpu_device();
        let dir = testdata!(dir);
        let toy = LmToy::load_with::<K>(&dir, name, &device, options);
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

    /// The Qwen3.5 toys, dense and with experts.
    #[test]
    #[serial]
    fn test_qwen3_5_toys() {
        let options = LmToyLoadOptions::default()
            .with_dropped("model.visual.")
            .with_dropped("mtp.");
        for name in ["toy", "toy_untied", "toy_moe", "toy_moe_untied"] {
            assert_same_logits::<Qwen3_5ConstructConfig>("qwen3_5", name, &options, from_qwen3_5);
        }
    }

    /// The Olmicro toys.
    #[test]
    #[serial]
    fn test_olmicro_toys() {
        for name in ["olmicro_toy", "olmicro_toy_gqa"] {
            assert_same_logits::<OlmicroConstructConfig>(
                "olmo",
                name,
                &LmToyLoadOptions::default(),
                from_olmicro,
            );
        }
    }
}
