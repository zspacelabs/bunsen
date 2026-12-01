//! # Llama prefabs
use crate::{
    blocks::transformers::embedding::RopeScaling,
    data::pretrained::{
        PrefabTable,
        Prefabs,
    },
    kits::language::generation::llama::LlamaContractConfig,
};

/// Llama 3.1's and 3.2's rotary scaling: NTK-by-parts (`rope_type: llama3`)
/// by `factor`, over the 8192 positions Llama 3 was trained on.
fn llama3_scaling(factor: f64) -> RopeScaling {
    RopeScaling::NtkByParts {
        factor,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        original_context: 8192,
    }
}

/// The prefab geometries, by name: each a [`LlamaContractConfig`] of one
/// checkpoint. Every one has an RMS epsilon of 1e-5.
impl LlamaContractConfig {
    /// `Llama-2-7b`'s geometry: 32000 tokens, 32 layers of width 4096, 32
    /// heads of width 128 (multi-head: as many key/value heads), an
    /// 11008-wide feed-forward, and a rotary base of 10^4, unscaled.
    pub fn llama_2_7b() -> Self {
        Self::new(32_000, 4096, 32, 32, 32, 128, 11008).with_rms_eps(1e-5)
    }

    /// `Llama-2-13b`'s geometry: 40 layers of width 5120, 40 heads of width
    /// 128 (multi-head), and a 13824-wide feed-forward.
    pub fn llama_2_13b() -> Self {
        Self::new(32_000, 5120, 40, 40, 40, 128, 13824).with_rms_eps(1e-5)
    }

    /// `Meta-Llama-3-8B`'s geometry: 128256 tokens, 32 layers of width 4096,
    /// 32 query and 8 key/value heads of width 128, a 14336-wide feed-forward,
    /// and a rotary base of 5 * 10^5, unscaled.
    pub fn llama_3_8b() -> Self {
        Self::new(128_256, 4096, 32, 32, 8, 128, 14336)
            .with_rms_eps(1e-5)
            .with_rope_theta(500_000.0)
    }

    /// `Llama-3.1-8B`'s geometry, and `Llama-Guard-3-8B`'s:
    /// [`llama_3_8b`](Self::llama_3_8b)'s, its rotary scaled by NTK-by-parts,
    /// a factor of 8 over 8192 positions.
    pub fn llama_3_1_8b() -> Self {
        Self::llama_3_8b().with_rope_scaling(llama3_scaling(8.0))
    }

    /// `Llama-3.2-1B`'s geometry: 16 layers of width 2048, 32 query and 8
    /// key/value heads of width 64, an 8192-wide feed-forward, the head tied
    /// to the embedding, and the rotary scaled by a factor of 32.
    pub fn llama_3_2_1b() -> Self {
        Self::new(128_256, 2048, 16, 32, 8, 64, 8192)
            .with_rms_eps(1e-5)
            .with_rope_theta(500_000.0)
            .with_rope_scaling(llama3_scaling(32.0))
            .with_tied_head(true)
    }

    /// `Llama-3.2-3B`'s geometry: 28 layers of width 3072, 24 query and 8
    /// key/value heads of width 128, an 8192-wide feed-forward, the head tied,
    /// and the rotary scaled by a factor of 32.
    pub fn llama_3_2_3b() -> Self {
        Self::new(128_256, 3072, 28, 24, 8, 128, 8192)
            .with_rms_eps(1e-5)
            .with_rope_theta(500_000.0)
            .with_rope_scaling(llama3_scaling(32.0))
            .with_tied_head(true)
    }

    /// `Llama-Guard-3-1B`'s geometry: [`llama_3_2_1b`](Self::llama_3_2_1b)'s
    /// layers, with a head of its own and the rotary scaled by a factor of 8.
    pub fn llama_guard_3_1b() -> Self {
        Self::llama_3_2_1b()
            .with_rope_scaling(llama3_scaling(8.0))
            .with_tied_head(false)
    }
}

/// The Llama prefabs: the geometries bunsen's rows instantiate, by name,
/// without weights.
///
/// A pretrained row names its prefab, so a name means a shape before any
/// bytes are fetched. A chat or instruct checkpoint has its pretrained
/// model's geometry.
impl Prefabs for LlamaContractConfig {
    const PREFABS: PrefabTable<Self> = &[
        ("llama-2-7b", Self::llama_2_7b),
        ("llama-2-13b", Self::llama_2_13b),
        ("llama-3-8b", Self::llama_3_8b),
        ("llama-3.1-8b", Self::llama_3_1_8b),
        ("llama-3.2-1b", Self::llama_3_2_1b),
        ("llama-3.2-3b", Self::llama_3_2_3b),
        ("llama-guard-3-1b", Self::llama_guard_3_1b),
    ];
    const PREFAB_TABLE: &'static str = "llama";
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        blocks::transformers::models::language_decoder::LmDecoderMeta,
        errors::testing::ErrorMatcher,
    };

    /// A prefab has its model's geometry: Llama 2 multi-head, Llama 3
    /// grouped-query, 3.2's heads tied, Guard 3 1B's its own; a name no
    /// prefab has is a `Lookup` refusal.
    #[test]
    fn test_prefabs() {
        // The rows' `config.json`s, under `testdata/llama/`.
        let config = LlamaContractConfig::expect_prefab("llama-2-13b");
        assert_eq!((config.d_model(), config.n_layers()), (5120, 40));
        assert_eq!(config.n_kv_heads, config.n_heads);
        assert_eq!(config.rope_scaling, RopeScaling::None);

        let config = LlamaContractConfig::expect_prefab("llama-3.2-1b");
        assert_eq!(
            (config.n_heads, config.n_kv_heads, config.head_dim),
            (32, 8, 64)
        );
        assert!(config.tied_head);
        assert_eq!(config.rope_scaling, llama3_scaling(32.0));

        let config = LlamaContractConfig::expect_prefab("llama-guard-3-1b");
        assert!(!config.tied_head);
        assert_eq!(config.rope_scaling, llama3_scaling(8.0));

        ErrorMatcher::lookup().assert_err(&LlamaContractConfig::try_prefab("llama-2-70b"));
    }
}
