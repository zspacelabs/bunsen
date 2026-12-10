//! # Mllama prefabs
use alloc::vec;

use crate::{
    data::pretrained::{
        PrefabTable,
        Prefabs,
    },
    kits::language::generation::{
        llama::LlamaContractConfig,
        mllama::blocks::{
            MllamaConfig,
            MllamaVisionConfig,
        },
    },
};

/// The prefab geometries, by name: each an [`MllamaConfig`] of one
/// checkpoint.
impl MllamaConfig {
    /// `Llama-3.2-11B-Vision-Instruct`'s geometry: a vision encoder of width
    /// 1280 over 560-pixel tiles (40 x 40 patches of 14), 16 heads, 32 local
    /// and 8 global layers, the outputs of local layers 3, 7, 15, 23 and 30
    /// with the last (7680 wide); and Llama 3.1 8B's decoder, 40 layers, 8 of
    /// them (3, 8, ..., 38) cross-attending; the image token 128256.
    pub fn llama_3_2_11b_vision_instruct() -> Self {
        Self::llama_3_2_11b_vision_at(560)
    }

    /// `Llama-3.2-11B-Vision`'s geometry: the Instruct model's, over
    /// 448-pixel tiles (32 x 32 patches).
    pub fn llama_3_2_11b_vision() -> Self {
        Self::llama_3_2_11b_vision_at(448)
    }

    /// The 11B geometry over `image_size`-pixel tiles.
    fn llama_3_2_11b_vision_at(image_size: usize) -> Self {
        Self::new(
            MllamaVisionConfig::new(
                1280,
                16,
                5120,
                32,
                8,
                image_size,
                14,
                vec![3, 7, 15, 23, 30],
            ),
            LlamaContractConfig {
                n_layers: 40,
                ..LlamaContractConfig::llama_3_1_8b()
            },
            vec![3, 8, 13, 18, 23, 28, 33, 38],
            128_256,
        )
    }
}

/// The Mllama prefabs: the geometries bunsen's rows instantiate, by name,
/// without weights.
impl Prefabs for MllamaConfig {
    const PREFABS: PrefabTable<Self> = &[
        ("llama-3.2-11b-vision", Self::llama_3_2_11b_vision),
        (
            "llama-3.2-11b-vision-instruct",
            Self::llama_3_2_11b_vision_instruct,
        ),
    ];
    const PREFAB_TABLE: &'static str = "mllama";
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::testing::ErrorMatcher;

    /// The prefabs differ in their tiles alone; a name no prefab has is a
    /// `Lookup` refusal.
    #[test]
    fn test_prefabs() {
        let base = MllamaConfig::expect_prefab("llama-3.2-11b-vision");
        let instruct = MllamaConfig::expect_prefab("llama-3.2-11b-vision-instruct");
        assert_eq!(
            (base.vision.n_tokens(), instruct.vision.n_tokens()),
            (1025, 1601)
        );
        assert_eq!(instruct.vision.d_output(), 7680);
        assert_eq!(instruct.text.n_layers, 40);
        ErrorMatcher::lookup().assert_err(&MllamaConfig::try_prefab("llama-3.2-90b-vision"));
    }
}
