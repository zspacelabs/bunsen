use super::*;
use crate::{
    burner::module::testing::assert_rekeys,
    errors::testing::ErrorMatcher,
    kits::images::{
        depth::depth_anything::{
            DepthAnythingContractConfig,
            DepthAnythingTemporalConfig,
        },
        support::vit::ViTContractConfig,
    },
};

/// `Video-Depth-Anything-Small`'s shape: `DINOv2-S` tapped at layers 2, 5,
/// 8 and 11, reassembled to 48, 96, 192 and 384, fused at 64, temporal over
/// 32 frames.
fn small() -> DepthAnythingContractConfig {
    DepthAnythingContractConfig::new(
        ViTContractConfig::new(518, 14, 384, 12, 6, 0).with_layer_scale(true),
        vec![2, 5, 8, 11],
        vec![48, 96, 192, 384],
        64,
    )
    .with_temporal(Some(DepthAnythingTemporalConfig::new()))
}

/// The motion modules sit, in upstream's order, on the laterals of levels 2
/// and 3 and on the carry of the fusion's steps 0 and 1, at their widths.
#[test]
fn test_motion_modules() {
    let modules = video_depth_anything_motion_modules(&small()).unwrap();
    let got: Vec<(&str, usize)> = modules
        .iter()
        .map(|m| (m.path.as_str(), m.channels))
        .collect();
    assert_eq!(
        got,
        [
            ("fusion.laterals.2.steps.0.", 192),
            ("fusion.laterals.3.steps.0.", 384),
            ("fusion.passes.0.steps.0.carry.steps.0.", 64),
            ("fusion.passes.0.steps.1.carry.steps.0.", 64),
        ]
    );
}

/// A policy of single images is refused: a Video Depth Anything checkpoint
/// is a temporal model's.
#[test]
fn test_refuses_a_policy_of_images() {
    let images = small().with_temporal(None);
    ErrorMatcher::constraint()
        .constraint_on("DepthAnythingContractConfig", "temporal")
        .assert_err(&video_depth_anything_rekey(&images).map(|_| ()));
}

/// The fused projections split: each block's `qkv` in three, each `GEGLU`'s
/// `proj` in its hidden values and its gate.
#[test]
fn test_row_splits() {
    let splits = video_depth_anything_row_splits();
    let suffixes: Vec<&str> = splits.iter().map(|s| s.suffix()).collect();
    for suffix in [
        ".ff.net.0.proj.weight",
        ".ff.net.0.proj.bias",
        ".attn.qkv.weight",
        ".attn.qkv.bias",
    ] {
        assert!(suffixes.contains(&suffix), "{suffix} in {suffixes:?}");
    }
}

/// The encoder's names (split) land on the vision encoder's canonical ones,
/// the mask token dropped; the head's on the dense model's paths, a
/// lateral's steps one on behind its motion module, the coarsest refine
/// block's first unit and every position table dropped.
#[test]
fn test_video_depth_anything_rekey() {
    let rekey = video_depth_anything_rekey(&small()).unwrap();
    let motion =
        |m: usize, rest: &str| format!("head.motion_modules.{m}.temporal_transformer.{rest}");
    let names = [
        (
            "pretrained.cls_token".to_string(),
            Some("backbone.encoder.tokens.cls_token"),
        ),
        (
            "pretrained.pos_embed".to_string(),
            Some("backbone.encoder.tokens.pos_embed"),
        ),
        ("pretrained.mask_token".to_string(), None),
        (
            "pretrained.patch_embed.proj.weight".to_string(),
            Some("backbone.encoder.patch_embed.projection.weight"),
        ),
        (
            "pretrained.blocks.11.attn.v.bias".to_string(),
            Some("backbone.encoder.stack.layers.11.attn.c_v.bias"),
        ),
        (
            "pretrained.blocks.0.ls2.gamma".to_string(),
            Some("backbone.encoder.stack.layers.0.mlp_layer_scale"),
        ),
        (
            "pretrained.blocks.4.mlp.fc1.weight".to_string(),
            Some("backbone.encoder.stack.layers.4.mlp.linear1.weight"),
        ),
        (
            "pretrained.norm.bias".to_string(),
            Some("backbone.encoder.stack.norm.bias"),
        ),
        (
            "head.projects.0.weight".to_string(),
            Some("reassemble.levels.0.project.steps.0.conv.weight"),
        ),
        (
            "head.resize_layers.1.bias".to_string(),
            Some("reassemble.levels.1.resample.bias"),
        ),
        (
            "head.resize_layers.3.weight".to_string(),
            Some("reassemble.levels.3.resample.steps.0.conv.weight"),
        ),
        (
            "head.scratch.layer1_rn.weight".to_string(),
            Some("fusion.laterals.0.steps.0.conv.weight"),
        ),
        (
            "head.scratch.layer3_rn.weight".to_string(),
            Some("fusion.laterals.2.steps.1.conv.weight"),
        ),
        (
            "head.scratch.layer4_rn.weight".to_string(),
            Some("fusion.laterals.3.steps.1.conv.weight"),
        ),
        (
            "head.scratch.refinenet4.resConfUnit1.conv2.weight".to_string(),
            None,
        ),
        (
            "head.scratch.refinenet4.resConfUnit2.conv1.weight".to_string(),
            Some("fusion.laterals.3.steps.2.path.steps.0.conv.weight"),
        ),
        (
            "head.scratch.refinenet4.out_conv.bias".to_string(),
            Some("fusion.laterals.3.steps.3.conv.bias"),
        ),
        (
            "head.scratch.refinenet3.resConfUnit1.conv2.bias".to_string(),
            Some("fusion.laterals.2.steps.2.path.steps.1.conv.bias"),
        ),
        (
            "head.scratch.refinenet1.resConfUnit1.conv1.weight".to_string(),
            Some("fusion.laterals.0.steps.1.path.steps.0.conv.weight"),
        ),
        (
            "head.scratch.refinenet3.resConfUnit2.conv2.weight".to_string(),
            Some("fusion.passes.0.steps.0.fuse.steps.0.path.steps.1.conv.weight"),
        ),
        (
            "head.scratch.refinenet1.out_conv.weight".to_string(),
            Some("fusion.passes.0.steps.2.fuse.steps.1.conv.weight"),
        ),
        (
            "head.scratch.output_conv1.weight".to_string(),
            Some("heads.0.stages.0.refine.steps.0.conv.weight"),
        ),
        (
            "head.scratch.output_conv2.0.bias".to_string(),
            Some("heads.0.stages.1.refine.steps.0.conv.bias"),
        ),
        (
            "head.scratch.output_conv2.2.weight".to_string(),
            Some("heads.0.stages.1.refine.steps.1.conv.weight"),
        ),
        (
            motion(0, "norm.weight"),
            Some("fusion.laterals.2.steps.0.norm.weight"),
        ),
        (
            motion(1, "proj_in.bias"),
            Some("fusion.laterals.3.steps.0.proj_in.bias"),
        ),
        (
            motion(2, "transformer_blocks.0.attention_blocks.1.to_q.weight"),
            Some("fusion.passes.0.steps.0.carry.steps.0.layers.0.attentions.1.c_q.weight"),
        ),
        (
            motion(3, "transformer_blocks.0.attention_blocks.0.pos_encoder.pe"),
            None,
        ),
        (
            motion(3, "transformer_blocks.0.ff.net.0.proj_gate.bias"),
            Some("fusion.passes.0.steps.1.carry.steps.0.layers.0.ff.gate_proj.bias"),
        ),
        (
            motion(3, "transformer_blocks.0.ff.net.2.weight"),
            Some("fusion.passes.0.steps.1.carry.steps.0.layers.0.ff.down_proj.weight"),
        ),
        (
            motion(0, "transformer_blocks.0.norms.1.bias"),
            Some("fusion.laterals.2.steps.0.layers.0.norms.1.bias"),
        ),
        (
            motion(0, "proj_out.weight"),
            Some("fusion.laterals.2.steps.0.proj_out.weight"),
        ),
    ];
    assert_rekeys(&rekey, names.iter().map(|(n, p)| (n.as_str(), *p)));
}
