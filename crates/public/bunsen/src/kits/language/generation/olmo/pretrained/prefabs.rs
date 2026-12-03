//! # `OLMo` prefabs
use crate::{
    data::pretrained::{
        PrefabTable,
        Prefabs,
    },
    kits::language::generation::olmo::OlmicroContractConfig,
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
}
