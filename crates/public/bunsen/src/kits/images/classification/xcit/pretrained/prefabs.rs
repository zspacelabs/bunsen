//! # `XCiT` prefabs

use crate::{
    data::pretrained::{
        PrefabTable,
        Prefabs,
    },
    kits::images::classification::xcit::XcitContractConfig,
};

impl XcitContractConfig {
    /// An `XCiT` of 1000 classes, as timm's `Xcit` builds its checkpoints:
    /// the class token's pool, the Fourier position encoding, two
    /// class-attention blocks, biased projections.
    fn xcit(
        image_size: usize,
        patch_size: usize,
        embed_dim: usize,
        depth: usize,
        num_heads: usize,
        tokens_norm: bool,
    ) -> Self {
        Self::new(image_size, patch_size, embed_dim, depth, num_heads, 1000)
            .with_tokens_norm(tokens_norm)
    }

    /// The `xcit_nano_12_p16_224` prefab: `XCiT-Nano12` in patches of 16 at 224
    /// pixels: 12 layers, 128 wide, 4 heads, the class token
    /// normalised in the class blocks.
    pub fn xcit_nano_12_p16_224() -> Self {
        Self::xcit(224, 16, 128, 12, 4, false)
    }

    /// The `xcit_nano_12_p16_384` prefab: `XCiT-Nano12` in patches of 16 at 384
    /// pixels.
    pub fn xcit_nano_12_p16_384() -> Self {
        Self::xcit(384, 16, 128, 12, 4, false)
    }

    /// The `xcit_tiny_12_p16_224` prefab: `XCiT-Tiny12` in patches of 16 at 224
    /// pixels: 12 layers, 192 wide, 4 heads, every token
    /// normalised in the class blocks.
    pub fn xcit_tiny_12_p16_224() -> Self {
        Self::xcit(224, 16, 192, 12, 4, true)
    }

    /// The `xcit_tiny_12_p16_384` prefab: `XCiT-Tiny12` in patches of 16 at 384
    /// pixels.
    pub fn xcit_tiny_12_p16_384() -> Self {
        Self::xcit(384, 16, 192, 12, 4, true)
    }

    /// The `xcit_small_12_p16_224` prefab: `XCiT-Small12` in patches of 16 at
    /// 224 pixels: 12 layers, 384 wide, 8 heads, every token
    /// normalised in the class blocks.
    pub fn xcit_small_12_p16_224() -> Self {
        Self::xcit(224, 16, 384, 12, 8, true)
    }

    /// The `xcit_small_12_p16_384` prefab: `XCiT-Small12` in patches of 16 at
    /// 384 pixels.
    pub fn xcit_small_12_p16_384() -> Self {
        Self::xcit(384, 16, 384, 12, 8, true)
    }

    /// The `xcit_tiny_24_p16_224` prefab: `XCiT-Tiny24` in patches of 16 at 224
    /// pixels: 24 layers, 192 wide, 4 heads, every token
    /// normalised in the class blocks.
    pub fn xcit_tiny_24_p16_224() -> Self {
        Self::xcit(224, 16, 192, 24, 4, true)
    }

    /// The `xcit_tiny_24_p16_384` prefab: `XCiT-Tiny24` in patches of 16 at 384
    /// pixels.
    pub fn xcit_tiny_24_p16_384() -> Self {
        Self::xcit(384, 16, 192, 24, 4, true)
    }

    /// The `xcit_small_24_p16_224` prefab: `XCiT-Small24` in patches of 16 at
    /// 224 pixels: 24 layers, 384 wide, 8 heads, every token
    /// normalised in the class blocks.
    pub fn xcit_small_24_p16_224() -> Self {
        Self::xcit(224, 16, 384, 24, 8, true)
    }

    /// The `xcit_small_24_p16_384` prefab: `XCiT-Small24` in patches of 16 at
    /// 384 pixels.
    pub fn xcit_small_24_p16_384() -> Self {
        Self::xcit(384, 16, 384, 24, 8, true)
    }

    /// The `xcit_medium_24_p16_224` prefab: `XCiT-Medium24` in patches of 16 at
    /// 224 pixels: 24 layers, 512 wide, 8 heads, every token
    /// normalised in the class blocks.
    pub fn xcit_medium_24_p16_224() -> Self {
        Self::xcit(224, 16, 512, 24, 8, true)
    }

    /// The `xcit_medium_24_p16_384` prefab: `XCiT-Medium24` in patches of 16 at
    /// 384 pixels.
    pub fn xcit_medium_24_p16_384() -> Self {
        Self::xcit(384, 16, 512, 24, 8, true)
    }

    /// The `xcit_large_24_p16_224` prefab: `XCiT-Large24` in patches of 16 at
    /// 224 pixels: 24 layers, 768 wide, 16 heads, every token
    /// normalised in the class blocks.
    pub fn xcit_large_24_p16_224() -> Self {
        Self::xcit(224, 16, 768, 24, 16, true)
    }

    /// The `xcit_large_24_p16_384` prefab: `XCiT-Large24` in patches of 16 at
    /// 384 pixels.
    pub fn xcit_large_24_p16_384() -> Self {
        Self::xcit(384, 16, 768, 24, 16, true)
    }

    /// The `xcit_nano_12_p8_224` prefab: `XCiT-Nano12` in patches of 8 at 224
    /// pixels: 12 layers, 128 wide, 4 heads, the class token
    /// normalised in the class blocks.
    pub fn xcit_nano_12_p8_224() -> Self {
        Self::xcit(224, 8, 128, 12, 4, false)
    }

    /// The `xcit_nano_12_p8_384` prefab: `XCiT-Nano12` in patches of 8 at 384
    /// pixels.
    pub fn xcit_nano_12_p8_384() -> Self {
        Self::xcit(384, 8, 128, 12, 4, false)
    }

    /// The `xcit_tiny_12_p8_224` prefab: `XCiT-Tiny12` in patches of 8 at 224
    /// pixels: 12 layers, 192 wide, 4 heads, every token
    /// normalised in the class blocks.
    pub fn xcit_tiny_12_p8_224() -> Self {
        Self::xcit(224, 8, 192, 12, 4, true)
    }

    /// The `xcit_tiny_12_p8_384` prefab: `XCiT-Tiny12` in patches of 8 at 384
    /// pixels.
    pub fn xcit_tiny_12_p8_384() -> Self {
        Self::xcit(384, 8, 192, 12, 4, true)
    }

    /// The `xcit_small_12_p8_224` prefab: `XCiT-Small12` in patches of 8 at 224
    /// pixels: 12 layers, 384 wide, 8 heads, every token
    /// normalised in the class blocks.
    pub fn xcit_small_12_p8_224() -> Self {
        Self::xcit(224, 8, 384, 12, 8, true)
    }

    /// The `xcit_small_12_p8_384` prefab: `XCiT-Small12` in patches of 8 at 384
    /// pixels.
    pub fn xcit_small_12_p8_384() -> Self {
        Self::xcit(384, 8, 384, 12, 8, true)
    }

    /// The `xcit_tiny_24_p8_224` prefab: `XCiT-Tiny24` in patches of 8 at 224
    /// pixels: 24 layers, 192 wide, 4 heads, every token
    /// normalised in the class blocks.
    pub fn xcit_tiny_24_p8_224() -> Self {
        Self::xcit(224, 8, 192, 24, 4, true)
    }

    /// The `xcit_tiny_24_p8_384` prefab: `XCiT-Tiny24` in patches of 8 at 384
    /// pixels.
    pub fn xcit_tiny_24_p8_384() -> Self {
        Self::xcit(384, 8, 192, 24, 4, true)
    }

    /// The `xcit_small_24_p8_224` prefab: `XCiT-Small24` in patches of 8 at 224
    /// pixels: 24 layers, 384 wide, 8 heads, every token
    /// normalised in the class blocks.
    pub fn xcit_small_24_p8_224() -> Self {
        Self::xcit(224, 8, 384, 24, 8, true)
    }

    /// The `xcit_small_24_p8_384` prefab: `XCiT-Small24` in patches of 8 at 384
    /// pixels.
    pub fn xcit_small_24_p8_384() -> Self {
        Self::xcit(384, 8, 384, 24, 8, true)
    }

    /// The `xcit_medium_24_p8_224` prefab: `XCiT-Medium24` in patches of 8 at
    /// 224 pixels: 24 layers, 512 wide, 8 heads, every token
    /// normalised in the class blocks.
    pub fn xcit_medium_24_p8_224() -> Self {
        Self::xcit(224, 8, 512, 24, 8, true)
    }

    /// The `xcit_medium_24_p8_384` prefab: `XCiT-Medium24` in patches of 8 at
    /// 384 pixels.
    pub fn xcit_medium_24_p8_384() -> Self {
        Self::xcit(384, 8, 512, 24, 8, true)
    }

    /// The `xcit_large_24_p8_224` prefab: `XCiT-Large24` in patches of 8 at 224
    /// pixels: 24 layers, 768 wide, 16 heads, every token
    /// normalised in the class blocks.
    pub fn xcit_large_24_p8_224() -> Self {
        Self::xcit(224, 8, 768, 24, 16, true)
    }

    /// The `xcit_large_24_p8_384` prefab: `XCiT-Large24` in patches of 8 at 384
    /// pixels.
    pub fn xcit_large_24_p8_384() -> Self {
        Self::xcit(384, 8, 768, 24, 16, true)
    }
}

/// The `XCiT` geometries by name, timm's architecture names: 28
/// [`XcitContractConfig`]s, seven sizes (`nano_12` to `large_24`) in patches
/// of 16 and of 8, at 224 and at 384 pixels, each with 1000 classes.
///
/// A prefab has no weights, and its size is the architecture's: a timm row
/// takes the classes and the size from its `config.json`. The layer scales'
/// initial value (timm's `eta`) only starts training, so it is not a knob.
impl Prefabs for XcitContractConfig {
    const PREFABS: PrefabTable<Self> = &[
        ("xcit_nano_12_p16_224", Self::xcit_nano_12_p16_224),
        ("xcit_nano_12_p16_384", Self::xcit_nano_12_p16_384),
        ("xcit_tiny_12_p16_224", Self::xcit_tiny_12_p16_224),
        ("xcit_tiny_12_p16_384", Self::xcit_tiny_12_p16_384),
        ("xcit_small_12_p16_224", Self::xcit_small_12_p16_224),
        ("xcit_small_12_p16_384", Self::xcit_small_12_p16_384),
        ("xcit_tiny_24_p16_224", Self::xcit_tiny_24_p16_224),
        ("xcit_tiny_24_p16_384", Self::xcit_tiny_24_p16_384),
        ("xcit_small_24_p16_224", Self::xcit_small_24_p16_224),
        ("xcit_small_24_p16_384", Self::xcit_small_24_p16_384),
        ("xcit_medium_24_p16_224", Self::xcit_medium_24_p16_224),
        ("xcit_medium_24_p16_384", Self::xcit_medium_24_p16_384),
        ("xcit_large_24_p16_224", Self::xcit_large_24_p16_224),
        ("xcit_large_24_p16_384", Self::xcit_large_24_p16_384),
        ("xcit_nano_12_p8_224", Self::xcit_nano_12_p8_224),
        ("xcit_nano_12_p8_384", Self::xcit_nano_12_p8_384),
        ("xcit_tiny_12_p8_224", Self::xcit_tiny_12_p8_224),
        ("xcit_tiny_12_p8_384", Self::xcit_tiny_12_p8_384),
        ("xcit_small_12_p8_224", Self::xcit_small_12_p8_224),
        ("xcit_small_12_p8_384", Self::xcit_small_12_p8_384),
        ("xcit_tiny_24_p8_224", Self::xcit_tiny_24_p8_224),
        ("xcit_tiny_24_p8_384", Self::xcit_tiny_24_p8_384),
        ("xcit_small_24_p8_224", Self::xcit_small_24_p8_224),
        ("xcit_small_24_p8_384", Self::xcit_small_24_p8_384),
        ("xcit_medium_24_p8_224", Self::xcit_medium_24_p8_224),
        ("xcit_medium_24_p8_384", Self::xcit_medium_24_p8_384),
        ("xcit_large_24_p8_224", Self::xcit_large_24_p8_224),
        ("xcit_large_24_p8_384", Self::xcit_large_24_p8_384),
    ];
    const PREFAB_TABLE: &'static str = "xcit";
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kits::images::support::testing::assert_prefabs_lower;

    /// Every prefab lowers, at its name's size and patch size.
    #[test]
    fn test_prefabs_lower() {
        assert_prefabs_lower::<XcitContractConfig>(28, |name, config| {
            let mut parts = name.rsplit('_');
            assert_eq!(
                config.image_size.to_string(),
                parts.next().unwrap(),
                "{name}"
            );
            assert_eq!(
                format!("p{}", config.patch_size),
                parts.next().unwrap(),
                "{name}"
            );
        });
    }
}
