//! # `BEiT` prefabs

use crate::{
    blocks::transformers::models::vision_encoder::TokenPoolKind,
    data::pretrained::{
        PrefabTable,
        Prefabs,
    },
    kits::images::classification::{
        beit::BeitContractConfig,
        vit::ViTContractConfig,
    },
};

impl BeitContractConfig {
    /// A `BEiT` of 1000 classes in 16 pixel patches, as timm's `Beit`
    /// builds its checkpoints: the patch tokens' mean and its norm, layer
    /// scale, and a relative position bias per layer, no position embedding.
    fn beit(
        image_size: usize,
        embed_dim: usize,
        depth: usize,
        num_heads: usize,
    ) -> Self {
        Self::new(
            ViTContractConfig::new(image_size, 16, embed_dim, depth, num_heads, 1000)
                .with_global_pool(TokenPoolKind::Avg)
                .with_layer_scale(true),
        )
    }

    /// The `beit_base_patch16_224` prefab: `BEiT-B` at 224 pixels: 12
    /// layers, 768 wide, 12 heads.
    pub fn beit_base_patch16_224() -> Self {
        Self::beit(224, 768, 12, 12)
    }

    /// The `beit_base_patch16_384` prefab: `BEiT-B` at 384 pixels.
    pub fn beit_base_patch16_384() -> Self {
        Self::beit(384, 768, 12, 12)
    }

    /// The `beit_large_patch16_224` prefab: `BEiT-L` at 224 pixels: 24
    /// layers, 1024 wide, 16 heads.
    pub fn beit_large_patch16_224() -> Self {
        Self::beit(224, 1024, 24, 16)
    }

    /// The `beit_large_patch16_384` prefab: `BEiT-L` at 384 pixels.
    pub fn beit_large_patch16_384() -> Self {
        Self::beit(384, 1024, 24, 16)
    }

    /// The `beit_large_patch16_512` prefab: `BEiT-L` at 512 pixels.
    pub fn beit_large_patch16_512() -> Self {
        Self::beit(512, 1024, 24, 16)
    }

    /// The `beitv2_base_patch16_224` prefab: `BEiT` v2's base at 224 pixels,
    /// the tree of `beit_base_patch16_224`.
    pub fn beitv2_base_patch16_224() -> Self {
        Self::beit(224, 768, 12, 12)
    }

    /// The `beitv2_large_patch16_224` prefab: `BEiT` v2's large at 224
    /// pixels, the tree of `beit_large_patch16_224`.
    pub fn beitv2_large_patch16_224() -> Self {
        Self::beit(224, 1024, 24, 16)
    }
}

/// The `BEiT` geometries by name, timm's architecture names: 7
/// [`BeitContractConfig`]s, each with 1000 classes: `BEiT`
/// (`beit_base_patch16_224` to `beit_large_patch16_512`) and `BEiT` v2
/// (`beitv2_base_patch16_224`, `beitv2_large_patch16_224`), one tree.
///
/// A prefab has no weights, and its size is the architecture's: a timm row
/// takes the classes and the size from its `config.json`. The layer scale's
/// initial value (timm's `init_values`) only starts training, so it is not a
/// knob.
impl Prefabs for BeitContractConfig {
    const PREFABS: PrefabTable<Self> = &[
        ("beit_base_patch16_224", Self::beit_base_patch16_224),
        ("beit_base_patch16_384", Self::beit_base_patch16_384),
        ("beit_large_patch16_224", Self::beit_large_patch16_224),
        ("beit_large_patch16_384", Self::beit_large_patch16_384),
        ("beit_large_patch16_512", Self::beit_large_patch16_512),
        ("beitv2_base_patch16_224", Self::beitv2_base_patch16_224),
        ("beitv2_large_patch16_224", Self::beitv2_large_patch16_224),
    ];
    const PREFAB_TABLE: &'static str = "beit";
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kits::images::support::testing::assert_prefabs_lower;

    /// Every prefab lowers, at its name's size.
    #[test]
    fn test_prefabs_lower() {
        assert_prefabs_lower::<BeitContractConfig>(7, |name, config| {
            let size = name.rsplit('_').next().unwrap();
            assert_eq!(config.vit.image_size.to_string(), size, "{name}");
        });
    }
}
