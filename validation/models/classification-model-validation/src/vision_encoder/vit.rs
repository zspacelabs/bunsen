//! The `vit` kit's rows, against timm: `ViT` and its variants (CLIP, `SigLIP`,
//! `DINOv2`, EVA, `AIMv2`, `FlexiViT`, `BEiT-3`, the register and hybrid
//! towers).

use validation_support::photos::PhotoFixtureLayout;

/// The `test => "row"` pairs of [`ROWS`]: `rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            vit_base_patch16_224_augreg2_in21k_ft_in1k => "timm/vit_base_patch16_224.augreg2_in21k_ft_in1k",
            vit_small_patch16_224_augreg_in21k => "timm/vit_small_patch16_224.augreg_in21k",
            vit_base_patch16_224_miil_in21k => "timm/vit_base_patch16_224_miil.in21k",
            vit_base_patch16_384_augreg_in21k_ft_in1k => "timm/vit_base_patch16_384.augreg_in21k_ft_in1k",
            vit_base_patch32_clip_224_laion400m_e32 => "timm/vit_base_patch32_clip_224.laion400m_e32",
            vit_small_patch16_224_dino => "timm/vit_small_patch16_224.dino",
            vit_base_patch32_clip_224_openai => "timm/vit_base_patch32_clip_224.openai",
            flexivit_small_1200ep_in1k => "timm/flexivit_small.1200ep_in1k",
            vit_little_patch16_reg1_gap_256_sbb_in12k => "timm/vit_little_patch16_reg1_gap_256.sbb_in12k",
            vit_small_patch14_reg4_dinov2_lvd142m => "timm/vit_small_patch14_reg4_dinov2.lvd142m",
            vit_xsmall_patch16_clip_224_tinyclip_yfcc15m => "timm/vit_xsmall_patch16_clip_224.tinyclip_yfcc15m",
            vit_base_patch32_siglip_gap_256_v2_webli => "timm/vit_base_patch32_siglip_gap_256.v2_webli",
            vit_base_patch16_radio_v3_c_radio => "timm/vit_base_patch16_radio_v3.c_radio",
            eva_large_patch14_196_in22k_ft_in1k => "timm/eva_large_patch14_196.in22k_ft_in1k",
            vit_base_patch16_rpn_224_sw_in1k => "timm/vit_base_patch16_rpn_224.sw_in1k",
            vit_base_patch16_siglip_224_webli => "timm/vit_base_patch16_siglip_224.webli",
            vit_base_patch32_siglip_256_v2_webli => "timm/vit_base_patch32_siglip_256.v2_webli",
            aimv2_large_patch14_224_apple_pt => "timm/aimv2_large_patch14_224.apple_pt",
            vit_giant_patch14_dinov2_lvd142m => "timm/vit_giant_patch14_dinov2.lvd142m",
            beit3_base_patch16_224_in22k_ft_in1k => "timm/beit3_base_patch16_224.in22k_ft_in1k",
            vit_small_r26_s32_224_augreg_in21k_ft_in1k => "timm/vit_small_r26_s32_224.augreg_in21k_ft_in1k",
            vit_base_r50_s16_384_orig_in21k_ft_in1k => "timm/vit_base_r50_s16_384.orig_in21k_ft_in1k",
            vit_tiny_r_s16_p8_224_augreg_in21k => "timm/vit_tiny_r_s16_p8_224.augreg_in21k",
        );
    };
}
rows!(
    /// The family's rows.
    pub const ROWS
);

/// Where the family's fixtures are.
pub const FIXTURES: PhotoFixtureLayout = crate::FIXTURES.in_testdata(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/testdata/vision_encoder/vit"
));

rows!(
    #[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
    crate::checks::check_row
);
