//! # `CaiT` prefabs

use crate::{
    data::pretrained::{
        PrefabTable,
        Prefabs,
    },
    kits::images::classification::{
        cait::CaitContractConfig,
        vit::ViTContractConfig,
    },
};

impl CaitContractConfig {
    /// A `CaiT` of 1000 classes in 16 pixel patches, as timm's `Cait` builds
    /// its checkpoints: the class token's pool, layer scale, talking heads,
    /// and two class-attention blocks; no pool's norm, which a timm config's
    /// `avg` pool would otherwise bring (timm's `Cait` normalises before it).
    fn cait(
        image_size: usize,
        embed_dim: usize,
        depth: usize,
        num_heads: usize,
    ) -> Self {
        Self::new(
            ViTContractConfig::new(image_size, 16, embed_dim, depth, num_heads, 1000)
                .with_layer_scale(true)
                .with_fc_norm(Some(false)),
        )
    }

    /// The `cait_xxs24_224` prefab: `CaiT-XXS24` at 224 pixels: 24 layers,
    /// 192 wide, 4 heads.
    pub fn cait_xxs24_224() -> Self {
        Self::cait(224, 192, 24, 4)
    }

    /// The `cait_xxs24_384` prefab: `CaiT-XXS24` at 384 pixels.
    pub fn cait_xxs24_384() -> Self {
        Self::cait(384, 192, 24, 4)
    }

    /// The `cait_xxs36_224` prefab: `CaiT-XXS36` at 224 pixels: 36 layers,
    /// 192 wide, 4 heads.
    pub fn cait_xxs36_224() -> Self {
        Self::cait(224, 192, 36, 4)
    }

    /// The `cait_xxs36_384` prefab: `CaiT-XXS36` at 384 pixels.
    pub fn cait_xxs36_384() -> Self {
        Self::cait(384, 192, 36, 4)
    }

    /// The `cait_xs24_384` prefab: `CaiT-XS24` at 384 pixels: 24 layers, 288
    /// wide, 6 heads.
    pub fn cait_xs24_384() -> Self {
        Self::cait(384, 288, 24, 6)
    }

    /// The `cait_s24_224` prefab: `CaiT-S24` at 224 pixels: 24 layers, 384
    /// wide, 8 heads.
    pub fn cait_s24_224() -> Self {
        Self::cait(224, 384, 24, 8)
    }

    /// The `cait_s24_384` prefab: `CaiT-S24` at 384 pixels.
    pub fn cait_s24_384() -> Self {
        Self::cait(384, 384, 24, 8)
    }

    /// The `cait_s36_384` prefab: `CaiT-S36` at 384 pixels: 36 layers, 384
    /// wide, 8 heads.
    pub fn cait_s36_384() -> Self {
        Self::cait(384, 384, 36, 8)
    }

    /// The `cait_m36_384` prefab: `CaiT-M36` at 384 pixels: 36 layers, 768
    /// wide, 16 heads.
    pub fn cait_m36_384() -> Self {
        Self::cait(384, 768, 36, 16)
    }

    /// The `cait_m48_448` prefab: `CaiT-M48` at 448 pixels: 48 layers, 768
    /// wide, 16 heads.
    pub fn cait_m48_448() -> Self {
        Self::cait(448, 768, 48, 16)
    }
}

/// The `CaiT` geometries by name, timm's architecture names: 10
/// [`CaitContractConfig`]s (`cait_xxs24_224` to `cait_m48_448`), each with
/// 1000 classes.
///
/// A prefab has no weights, and its size is the architecture's: a timm row
/// takes the classes and the size from its `config.json`. The layer scale's
/// initial value (timm's `init_values`) only starts training, so it is not a
/// knob.
impl Prefabs for CaitContractConfig {
    const PREFABS: PrefabTable<Self> = &[
        ("cait_xxs24_224", Self::cait_xxs24_224),
        ("cait_xxs24_384", Self::cait_xxs24_384),
        ("cait_xxs36_224", Self::cait_xxs36_224),
        ("cait_xxs36_384", Self::cait_xxs36_384),
        ("cait_xs24_384", Self::cait_xs24_384),
        ("cait_s24_224", Self::cait_s24_224),
        ("cait_s24_384", Self::cait_s24_384),
        ("cait_s36_384", Self::cait_s36_384),
        ("cait_m36_384", Self::cait_m36_384),
        ("cait_m48_448", Self::cait_m48_448),
    ];
    const PREFAB_TABLE: &'static str = "cait";
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kits::images::support::testing::assert_prefabs_lower;

    /// Every prefab lowers, at its name's size.
    #[test]
    fn test_prefabs_lower() {
        assert_prefabs_lower::<CaitContractConfig>(10, |name, config| {
            let size = name.rsplit('_').next().unwrap();
            assert_eq!(config.vit.image_size.to_string(), size, "{name}");
        });
    }
}
