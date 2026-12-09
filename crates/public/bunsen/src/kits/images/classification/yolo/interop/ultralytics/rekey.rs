//! The state-dict names.

use alloc::{
    format,
    string::{
        String,
        ToString,
    },
    vec,
};

use crate::{
    blocks::maps::{
        MapAggregate2dConfig,
        MapAggregateEntryConfig,
        MapStep2dConfig,
    },
    burner::module::Rekey,
    errors::BunsenResult,
    kits::images::{
        classification::yolo::YoloClassifierContractConfig,
        support::ultralytics::interop::{
            ultralytics_conv_rekey,
            ultralytics_layers_rekey,
        },
    },
};

/// A residual pair's names: its convs (`cv1`, `cv2`) onto its path's
/// steps.
fn pair_rekey() -> Rekey {
    Rekey::keep_rest()
        .mount("cv1.", "path.steps.0.", ultralytics_conv_rekey())
        .mount("cv2.", "path.steps.1.", ultralytics_conv_rekey())
}

/// A spatial attention's names: its fused projection (`qkv`), positional
/// branch (`pe`) and output projection (`proj`).
fn attention_rekey() -> Rekey {
    Rekey::keep_rest()
        .mount("qkv.", "qkv.", ultralytics_conv_rekey())
        .mount("pe.", "positional.", ultralytics_conv_rekey())
        .mount("proj.", "projection.", ultralytics_conv_rekey())
}

/// An aggregation's names, by its shape:
/// - an entry of halves: its conv (`cv1`) onto the entry, the fuse (`cv2`) onto
///   the fuse;
/// - an entry of two projections (a nested aggregation): the chain's (`cv1`)
///   and the bypass's (`cv2`) onto the entry's, the fuse (`cv3`) onto the fuse;
/// - a chain of units (`m.{j}`): a residual pair's convs, or a nested
///   aggregation's, onto chain step `j`;
/// - a chain of attention layers (`m.{i}`, each two residual steps): the
///   attention (`attn`) onto step `2i`'s, the feed-forward's convs (`ffn.0`,
///   `ffn.1`) onto step `2i + 1`'s path.
fn aggregation_rekey(agg: &MapAggregate2dConfig) -> Rekey {
    let rekey = match &agg.entry {
        MapAggregateEntryConfig::Projections(_) => Rekey::keep_rest()
            .mount("cv1.", "entry.chain.", ultralytics_conv_rekey())
            .mount("cv2.", "entry.bypass.", ultralytics_conv_rekey())
            .mount("cv3.", "fuse.", ultralytics_conv_rekey()),
        MapAggregateEntryConfig::Halves(_) | MapAggregateEntryConfig::Whole(_) => {
            Rekey::keep_rest()
                .mount("cv1.", "entry.", ultralytics_conv_rekey())
                .mount("cv2.", "fuse.", ultralytics_conv_rekey())
        }
    };
    let attention_layers = matches!(
        agg.chain.steps.first(),
        Some(MapStep2dConfig::Residual(r))
            if matches!(r.path.steps.first(), Some(MapStep2dConfig::SpatialAttention(_)))
    );
    if attention_layers {
        return (0..agg.chain.steps.len() / 2).fold(rekey, |rekey, i| {
            rekey
                .mount(
                    format!("m.{i}.attn."),
                    format!("chain.steps.{}.path.steps.0.", 2 * i),
                    attention_rekey(),
                )
                .mount(
                    format!("m.{i}.ffn.0."),
                    format!("chain.steps.{}.path.steps.0.", 2 * i + 1),
                    ultralytics_conv_rekey(),
                )
                .mount(
                    format!("m.{i}.ffn.1."),
                    format!("chain.steps.{}.path.steps.1.", 2 * i + 1),
                    ultralytics_conv_rekey(),
                )
        });
    }
    match agg.chain.steps.first() {
        Some(MapStep2dConfig::Aggregate(nested)) => {
            rekey.mount_indexed("m.", "chain.steps.", aggregation_rekey(nested))
        }
        _ => rekey.mount_indexed("m.", "chain.steps.", pair_rekey()),
    }
}

/// A stage step's names: a conv block's, or an aggregation's.
fn step_rekey(step: &MapStep2dConfig) -> Rekey {
    match step {
        MapStep2dConfig::Aggregate(agg) => aggregation_rekey(agg),
        _ => ultralytics_conv_rekey(),
    }
}

/// The classifier head's names: its conv (`conv`) onto the pre-pool conv,
/// its `linear` onto the head's `fc`.
fn head_rekey() -> Rekey {
    Rekey::keep_rest()
        .mount("conv.", "pre_pool.steps.0.", ultralytics_conv_rekey())
        .rename("linear.", "head.fc.")
}

/// A released YOLO classifier's state-dict names, for `config`'s
/// structure, onto a
/// [`ConvNetModel`](crate::blocks::images::models::conv_net::ConvNetModel)'s
/// paths, the batch norms' counters dropped.
///
/// The checkpoint numbers its layers in order: layer 0 is the stem's conv;
/// then each stage's steps, in turn (its strided conv, its cross-stage block,
/// and in `YOLO11`'s last stage the attention aggregation); then the head.
///
/// | layer | ultralytics | bunsen |
/// |---|---|---|
/// | 0 | `model.0.{conv,bn}` | `stem.steps.0.{conv,norm}` |
/// | a stage's step `j` | `model.{i}.{conv,bn}` (a conv) | `stages.{k}.steps.{j}.{conv,norm}` |
/// | | `model.{i}.cv1`, `.cv2` (an aggregation) | `stages.{k}.steps.{j}.entry`, `.fuse` |
/// | | `model.{i}.m.{u}.cv1`, `.cv2` (a pair) | `….chain.steps.{u}.path.steps.{0,1}` |
/// | | `model.{i}.m.{u}.cv1`, `.cv2`, `.cv3` (nested) | `….chain.steps.{u}.entry.{chain,bypass}`, `.fuse` |
/// | | `model.{i}.m.{a}.attn.{qkv,pe,proj}` | `….chain.steps.{2a}.path.steps.0.{qkv,positional,projection}` |
/// | | `model.{i}.m.{a}.ffn.{0,1}` | `….chain.steps.{2a+1}.path.steps.{0,1}` |
/// | last | `model.{n}.conv`, `model.{n}.linear` | `pre_pool.steps.0`, `head.fc` |
///
/// # Errors
///
/// As [`YoloClassifierContractConfig::try_to_conv_net`].
///
/// ```rust
/// use bunsen::kits::images::classification::yolo::{
///     YoloClassifierContractConfig,
///     interop::ultralytics::yolo_classifier_rekey,
/// };
///
/// let rekey =
///     yolo_classifier_rekey(&YoloClassifierContractConfig::yolov8n_cls())
///         .unwrap();
/// assert_eq!(
///     rekey.apply("model.4.m.1.cv2.bn.running_mean").as_deref(),
///     Some("stages.1.steps.1.chain.steps.1.path.steps.1.norm.running_mean")
/// );
/// assert_eq!(
///     rekey.apply("model.9.linear.weight").as_deref(),
///     Some("head.fc.weight")
/// );
/// ```
pub fn yolo_classifier_rekey(config: &YoloClassifierContractConfig) -> BunsenResult<Rekey> {
    let structure = config.try_to_conv_net()?;
    let mut layers = vec![(0, "stem.steps.0.".to_string(), ultralytics_conv_rekey())];
    for (k, stage) in structure.stages.iter().enumerate() {
        for (j, step) in stage.steps.iter().enumerate() {
            layers.push((
                layers.len(),
                format!("stages.{k}.steps.{j}."),
                step_rekey(step),
            ));
        }
    }
    layers.push((layers.len(), String::new(), head_rekey()));
    Ok(ultralytics_layers_rekey(layers))
}
