//! # `OLMo` prefabs
use crate::{
    data::pretrained::{
        PrefabTable,
        Prefabs,
    },
    kits::language::generation::olmo::{
        OlmicroContractConfig,
        OlmoeContractConfig,
        OlmoeSparseMoeConfig,
    },
};

/// The prefab geometries, by name: each an [`OlmicroContractConfig`] of one
/// checkpoint.
impl OlmicroContractConfig {
    /// A published Olmicro: 100352 tokens (the Olmo 3 tokenizer's 100278,
    /// padded), heads of width 128, the linear layers' heads the attention's
    /// query heads (key width 128, value width 256), the embedding scaled by
    /// `√d_model` (stated, as the `config.json`s state it), every fifth layer
    /// full, a feed-forward eight times the
    /// width, a head of its own.
    fn olmicro(
        d_model: usize,
        n_layers: usize,
        heads: [usize; 2],
    ) -> Self {
        let [n_heads, n_kv_heads] = heads;
        Self::new(
            100_352,
            d_model,
            n_layers,
            n_heads,
            n_kv_heads,
            128,
            8 * d_model,
            n_heads,
            n_heads,
            128,
            256,
        )
        .with_embed_scale(Some((d_model as f64).sqrt()))
        .with_layer_kinds(Self::default_layer_kinds(n_layers))
    }

    /// `olmicro-275m-base`'s geometry: 10 layers of width 640, 8 query and
    /// key/value heads.
    pub fn olmicro_275m() -> Self {
        Self::olmicro(640, 10, [8, 8])
    }

    /// `olmicro-450m-base`'s geometry: 15 layers of width 768, 8 query and
    /// key/value heads.
    pub fn olmicro_450m() -> Self {
        Self::olmicro(768, 15, [8, 8])
    }

    /// `olmicro-810m-base`'s geometry: 15 layers of width 1024, 16 query and
    /// 8 key/value heads.
    pub fn olmicro_810m() -> Self {
        Self::olmicro(1024, 15, [16, 8])
    }

    /// `olmicro-1.4b-base`'s geometry: 20 layers of width 1280, 16 query and
    /// 8 key/value heads.
    pub fn olmicro_1_4b() -> Self {
        Self::olmicro(1280, 20, [16, 8])
    }

    /// `olmicro-2.7b-base`'s geometry: 30 layers of width 1536, 16 query and
    /// 8 key/value heads.
    pub fn olmicro_2_7b() -> Self {
        Self::olmicro(1536, 30, [16, 8])
    }
}

/// The Olmicro prefabs: the geometries bunsen's rows instantiate, by name,
/// without weights.
///
/// A pretrained row names its prefab, so a name means a shape before any
/// bytes are fetched; a row's training checkpoints (its revisions) have its
/// geometry. The `config.json`s are not committed: the validation crate
/// checks each prefab against its rows' files.
impl Prefabs for OlmicroContractConfig {
    const PREFABS: PrefabTable<Self> = &[
        ("olmicro-275m", Self::olmicro_275m),
        ("olmicro-450m", Self::olmicro_450m),
        ("olmicro-810m", Self::olmicro_810m),
        ("olmicro-1.4b", Self::olmicro_1_4b),
        ("olmicro-2.7b", Self::olmicro_2_7b),
    ];
    const PREFAB_TABLE: &'static str = "olmo";
}

/// The `OLMoE` prefab geometries, by name: each an [`OlmoeContractConfig`] of
/// one checkpoint.
impl OlmoeContractConfig {
    /// `OLMoE-1B-7B`'s geometry, every release's (0924 and 0125, base and
    /// chat): 16 layers of width 2048, 16 query and key/value heads of 128,
    /// 50304 tokens (the tokenizer's 50281, padded), each layer's 64 experts
    /// of width 1024, 8 per token, unrenormalized; a rotary base of 10⁴, an
    /// RMS epsilon of 1e-5, a head of its own.
    pub fn olmoe_1b_7b() -> Self {
        Self::new(50_304, 2048, 16, 16, 16, 128, 1024)
            .with_moe(Some(OlmoeSparseMoeConfig::new(64, 8, 1024)))
    }
}

/// The `OLMoE` prefabs: the geometries bunsen's rows instantiate, by name,
/// without weights. Every row, and every revision of one, has the one
/// geometry. The `config.json`s are not committed: the validation crate
/// checks the prefab against its rows' files.
impl Prefabs for OlmoeContractConfig {
    const PREFABS: PrefabTable<Self> = &[("olmoe-1b-7b", Self::olmoe_1b_7b)];
    const PREFAB_TABLE: &'static str = "olmoe";
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        blocks::transformers::models::language_decoder::LmDecoderMeta,
        errors::testing::ErrorMatcher,
        kits::language::generation::olmo::OlmicroLayerKind,
    };

    /// Every prefab is a hybrid of every fifth layer full, its embedding
    /// scaled by √d; the 810M and up group their attention's heads.
    #[test]
    fn test_prefabs() {
        for (name, prefab) in OlmicroContractConfig::PREFABS {
            let config = prefab();
            config.try_stack().unwrap();
            assert_eq!(config.kinds()[4], OlmicroLayerKind::Full, "{name}");
            assert_eq!(config.kinds()[3], OlmicroLayerKind::Linear, "{name}");
            assert_eq!(
                config.applied_embed_scale(),
                (config.d_model as f64).sqrt(),
                "{name}"
            );
        }
        let small = OlmicroContractConfig::expect_prefab("olmicro-275m");
        assert_eq!(
            (small.d_model(), small.n_layers(), small.n_kv_heads()),
            (640, 10, 8)
        );
        let large = OlmicroContractConfig::expect_prefab("olmicro-2.7b");
        assert_eq!(
            (large.d_model(), large.n_layers(), large.n_kv_heads()),
            (1536, 30, 8)
        );
        assert_eq!(large.d_ff, 12288);
        ErrorMatcher::lookup().assert_err(&OlmicroContractConfig::try_prefab("olmicro-7b"));
    }

    /// The `OLMoE` prefab: every layer's 64 experts, 8 per token.
    #[test]
    fn test_olmoe_prefab() {
        let config = OlmoeContractConfig::expect_prefab("olmoe-1b-7b");
        assert_eq!(
            (config.d_model(), config.n_layers(), config.n_kv_heads()),
            (2048, 16, 16)
        );
        let moe = config.moe.as_ref().unwrap();
        assert_eq!((moe.n_experts, moe.top_k, moe.d_expert), (64, 8, 1024));
        ErrorMatcher::lookup().assert_err(&OlmoeContractConfig::try_prefab("olmoe-1b-7b-0924"));
    }
}
