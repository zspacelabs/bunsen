//! The state-dict names.

use alloc::{
    format,
    string::{
        String,
        ToString,
    },
    vec,
    vec::Vec,
};

use burn::nn::interpolate::InterpolateMode;

use crate::{
    blocks::{
        images::{
            models::dense_prediction::{
                DenseBackboneConfig,
                DensePredictionStructureConfig,
            },
            pyramid::{
                PyramidMerge,
                PyramidResampleConfig,
            },
        },
        maps::{
            MapAggregate2dConfig,
            MapAggregateEntryConfig,
            MapSeq2dConfig,
            MapShortcut2dConfig,
            MapStep2dConfig,
        },
    },
    burner::module::Rekey,
    errors::{
        BunsenError,
        BunsenResult,
    },
};

/// The prefix of layer `index`'s tensors: `model.{index}.`.
pub fn ultralytics_layer_prefix(index: usize) -> String {
    format!("model.{index}.")
}

/// A conv block's names onto a
/// [`ConvBlock2d`](crate::blocks::conv::ConvBlock2d)'s: `conv.` stays, and
/// `bn.` is its `norm.`.
///
/// ```rust
/// use bunsen::kits::images::support::ultralytics::interop::ultralytics_conv_rekey;
///
/// let rekey = ultralytics_conv_rekey();
/// assert_eq!(rekey.apply("bn.running_var").as_deref(), Some("norm.running_var"));
/// assert_eq!(rekey.apply("conv.weight").as_deref(), Some("conv.weight"));
/// ```
pub fn ultralytics_conv_rekey() -> Rekey {
    Rekey::keep_rest().rename("bn.", "norm.")
}

/// A checkpoint's layers onto a model: each `(index, to, sub)` mounts layer
/// `index`'s names ([`ultralytics_layer_prefix`]) under `to`, by `sub`. The
/// batch norms' `num_batches_tracked` counters are dropped; a name no layer
/// claims keeps its own, so a load reports it.
///
/// ```rust
/// use bunsen::kits::images::support::ultralytics::interop::{
///     ultralytics_conv_rekey,
///     ultralytics_layers_rekey,
/// };
///
/// let rekey = ultralytics_layers_rekey([
///     (0, "stem.steps.0.".to_string(), ultralytics_conv_rekey()),
///     (1, "stages.0.steps.0.".to_string(), ultralytics_conv_rekey()),
/// ]);
/// assert_eq!(
///     rekey.apply("model.1.bn.weight").as_deref(),
///     Some("stages.0.steps.0.norm.weight")
/// );
/// assert_eq!(rekey.apply("model.0.bn.num_batches_tracked"), None);
/// ```
pub fn ultralytics_layers_rekey(layers: impl IntoIterator<Item = (usize, String, Rekey)>) -> Rekey {
    layers.into_iter().fold(
        Rekey::keep_rest().drop_suffix(".num_batches_tracked"),
        |rekey, (index, to, sub)| rekey.mount(ultralytics_layer_prefix(index), to, sub),
    )
}

/// A checkpoint's layers: each layer's index, the path its names mount at,
/// and its names ([`ultralytics_layers_rekey`]'s input).
pub type UltralyticsLayerTable = Vec<(usize, String, Rekey)>;

/// A released YOLO dense model's layers below its head, for `structure`'s
/// backbone and fusion; and the head's layer index, the next.
///
/// The checkpoint numbers its layers in order: the backbone (layer 0 the
/// stem's conv, then each stage's steps); then each fusion step's three
/// layers (its resample, which a nearest upsample has no weights for; its
/// concat; its fuse).
///
/// | layers | ultralytics | bunsen |
/// |---|---|---|
/// | backbone | `model.{i}.…` | `backbone.stem.steps.0`, `backbone.stages.{k}.steps.{j}` |
/// | a fusion step's resample | `model.{i}.{conv,bn}` | `fusion.passes.{p}.steps.{s}.resample.steps.0` |
/// | a fusion step's fuse | `model.{i}.cv1`, `.cv2`, `.m.{u}` | `fusion.passes.{p}.steps.{s}.fuse.steps.0.…` |
///
/// # Errors
///
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
/// backbone other than a conv net, or for a resample in the fusion other than a
/// nearest upsample ([`PyramidResampleConfig::nearest`]) or steps: a transposed
/// conv, or another interpolation (no release has one).
pub fn ultralytics_dense_layers(
    structure: &DensePredictionStructureConfig
) -> BunsenResult<(UltralyticsLayerTable, usize)> {
    let DenseBackboneConfig::ConvNet(net) = &structure.backbone else {
        return Err(BunsenError::unsupported(
            "a backbone other than a conv net in a YOLO model",
        ));
    };
    let mut layers = vec![(
        0,
        "backbone.stem.steps.0.".to_string(),
        ultralytics_conv_rekey(),
    )];
    for (k, stage) in net.stages.iter().enumerate() {
        for (j, step) in stage.steps.iter().enumerate() {
            layers.push((
                layers.len(),
                format!("backbone.stages.{k}.steps.{j}."),
                ultralytics_step_rekey(step),
            ));
        }
    }
    // Each fusion step is three layers: its resample, its concat, its fuse.
    let mut index = layers.len();
    let seq = |layers: &mut UltralyticsLayerTable, index: &mut usize, seq: &MapSeq2dConfig, at| {
        for (j, step) in seq.steps.iter().enumerate() {
            layers.push((
                *index,
                format!("{at}.steps.{j}."),
                ultralytics_step_rekey(step),
            ));
            *index += 1;
        }
    };
    if !structure.fusion.laterals.is_empty() {
        return Err(BunsenError::unsupported("laterals in a YOLO fusion"));
    }
    for (p, pass) in structure.fusion.passes.iter().enumerate() {
        for (s, step) in pass.steps.iter().enumerate() {
            let at = format!("fusion.passes.{p}.steps.{s}");
            match &step.resample {
                PyramidResampleConfig::Interpolate(up)
                    if matches!(up.mode, InterpolateMode::Nearest) =>
                {
                    index += 1
                }
                PyramidResampleConfig::Steps(steps) => {
                    seq(&mut layers, &mut index, steps, format!("{at}.resample"));
                }
                PyramidResampleConfig::Transposed(_)
                | PyramidResampleConfig::Interpolate(_)
                | PyramidResampleConfig::Resize(_) => {
                    return Err(BunsenError::unsupported(
                        "a resample other than nearest or steps in a YOLO fusion",
                    ));
                }
            }
            if step.merge != PyramidMerge::Concat {
                return Err(BunsenError::unsupported(
                    "a merge other than a concatenation in a YOLO fusion",
                ));
            }
            index += 1;
            seq(&mut layers, &mut index, &step.fuse, format!("{at}.fuse"));
        }
    }
    Ok((layers, index))
}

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

/// A pair-then-attention unit's names (`YOLO26`'s): the pair (`0.cv1`,
/// `0.cv2`) onto its path's first step, the attention layer's attention
/// (`1.attn`) and feed-forward (`1.ffn.0`, `1.ffn.1`) onto its second and
/// third steps'.
fn pair_then_attention_rekey() -> Rekey {
    Rekey::keep_rest()
        .mount("0.", "path.steps.0.", pair_rekey())
        .mount("1.attn.", "path.steps.1.path.steps.0.", attention_rekey())
        .mount(
            "1.ffn.0.",
            "path.steps.2.path.steps.0.",
            ultralytics_conv_rekey(),
        )
        .mount(
            "1.ffn.1.",
            "path.steps.2.path.steps.1.",
            ultralytics_conv_rekey(),
        )
}

/// Whether `step` is a pair-then-attention unit: a sequence step (a residual
/// adding nothing) of a pair and an attention layer's two residual steps.
fn is_pair_then_attention(step: &MapStep2dConfig) -> bool {
    let MapStep2dConfig::Residual(unit) = step else {
        return false;
    };
    matches!(unit.shortcut, MapShortcut2dConfig::PathOnly)
        && unit.path.steps.len() == 3
        && matches!(
            &unit.path.steps[1],
            MapStep2dConfig::Residual(r)
                if matches!(r.path.steps.first(), Some(MapStep2dConfig::SpatialAttention(_)))
        )
}

/// An aggregation's names, by its shape:
/// - an entry of halves: its conv (`cv1`) onto the entry, the fuse (`cv2`) onto
///   the fuse;
/// - an entry of two projections (a nested aggregation): the chain's (`cv1`)
///   and the bypass's (`cv2`) onto the entry's, the fuse (`cv3`) onto the fuse;
/// - a chain of units (`m.{j}`): a residual pair's convs, a nested
///   aggregation's, or a pair-then-attention unit's, onto chain step `j`;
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
        Some(step) if is_pair_then_attention(step) => {
            rekey.mount_indexed("m.", "chain.steps.", pair_then_attention_rekey())
        }
        _ => rekey.mount_indexed("m.", "chain.steps.", pair_rekey()),
    }
}

/// A layer-table step's names onto a map step of a YOLO model's: a conv
/// block's (`conv`, `bn`); an aggregation's, or one under a residual (its
/// path's one step: `YOLO26`'s pooling aggregation, which adds its input), by
/// its shape:
/// - an entry of halves or a whole entry: its conv (`cv1`) onto the entry, the
///   fuse (`cv2`) onto the fuse;
/// - an entry of two projections (a nested aggregation): the chain's (`cv1`)
///   and the bypass's (`cv2`) onto the entry's, the fuse (`cv3`) onto the fuse;
/// - a chain of pairs or nested aggregations (`m.{j}`) onto chain step `j`;
/// - a chain of attention layers (`m.{i}`): the attention (`attn`) onto step
///   `2i`'s, the feed-forward's convs (`ffn.0`, `ffn.1`) onto step `2i + 1`'s
///   path.
///
/// ```rust
/// use bunsen::{
///     blocks::{
///         conv::ConvBlock2dConfig,
///         maps::MapStep2dConfig,
///     },
///     kits::images::support::ultralytics::interop::ultralytics_step_rekey,
/// };
/// use burn::nn::conv::Conv2dConfig;
///
/// let conv = MapStep2dConfig::Conv(ConvBlock2dConfig::new(
///     Conv2dConfig::new([3, 8], [3, 3]),
/// ));
/// assert_eq!(
///     ultralytics_step_rekey(&conv).apply("bn.weight").as_deref(),
///     Some("norm.weight")
/// );
/// ```
pub fn ultralytics_step_rekey(step: &MapStep2dConfig) -> Rekey {
    match step {
        MapStep2dConfig::Aggregate(agg) => aggregation_rekey(agg),
        MapStep2dConfig::Residual(residual) => match residual.path.steps.as_slice() {
            [MapStep2dConfig::Aggregate(agg)] => {
                Rekey::keep_rest().mount("", "path.steps.0.", aggregation_rekey(agg))
            }
            _ => ultralytics_conv_rekey(),
        },
        _ => ultralytics_conv_rekey(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        blocks::images::models::dense_prediction::testing::toy_vision_encoder_dense_structure,
        errors::testing::ErrorMatcher,
    };

    /// A dense model over a vision encoder has no ultralytics layer table:
    /// `Unsupported`, not a panic.
    #[test]
    fn test_vision_encoder_backbone_is_unsupported() {
        let structure = toy_vision_encoder_dense_structure(Vec::new());
        ErrorMatcher::unsupported()
            .message_contains("a backbone other than a conv net")
            .assert_err(&ultralytics_dense_layers(&structure));
    }
}
