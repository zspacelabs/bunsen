//! The config conversion.

use alloc::{
    format,
    string::String,
    vec,
    vec::Vec,
};
use std::path::Path;

use serde::Deserialize;

use crate::{
    blocks::{
        images::patching::pos_embed_resample::PosEmbedResample,
        norm::BunsenLayerNormConfig,
    },
    errors::{
        BunsenError,
        BunsenResult,
    },
    kits::{
        images::{
            depth::depth_anything::{
                DepthAnythingContractConfig,
                DepthAnythingOutput,
            },
            support::vit::ViTContractConfig,
        },
        support::transformers::interop::{
            TransformersConfigJson,
            config_from_path,
            config_from_str,
        },
    },
};

/// A `transformers` `DepthAnythingForDepthEstimation`'s `config.json`
/// (`model_type` `depth_anything`), under `transformers`' names, with
/// `DepthAnythingConfig`'s defaults for the fields a file leaves out. Fields
/// the model does not read are not kept.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct DepthAnythingConfigMirror {
    /// The backbone's section: a `DINOv2`'s.
    pub backbone_config: Dinov2ConfigMirror,

    /// A timm backbone's name, in place of `backbone_config`; bunsen reads
    /// none.
    #[serde(default)]
    pub backbone: Option<String>,

    /// Whether the backbone is timm's; bunsen reads none.
    #[serde(default)]
    pub use_timm_backbone: bool,

    /// The patch side the head's output size is counted in: the backbone's.
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,

    /// The reassemble's input width: the backbone's `hidden_size`.
    #[serde(default = "default_reassemble_hidden_size")]
    pub reassemble_hidden_size: usize,

    /// Each tap's resample factor, finest first.
    #[serde(default = "default_reassemble_factors")]
    pub reassemble_factors: Vec<f64>,

    /// Each tap's width after its projection, finest first.
    #[serde(default = "default_neck_hidden_sizes")]
    pub neck_hidden_sizes: Vec<usize>,

    /// The fusion's width.
    #[serde(default = "default_fusion_hidden_size")]
    pub fusion_hidden_size: usize,

    /// The fusion output the head reads: the last, the finest.
    #[serde(default = "default_head_in_index")]
    pub head_in_index: i64,

    /// The head's hidden width.
    #[serde(default = "default_head_hidden_size")]
    pub head_hidden_size: usize,

    /// `relative` or `metric`.
    #[serde(default = "default_depth_estimation_type")]
    pub depth_estimation_type: String,

    /// What the head's last activation is multiplied by: a metric head's
    /// largest depth; 1, `DepthAnythingConfig`'s default, for a relative
    /// one.
    #[serde(default = "default_max_depth")]
    pub max_depth: Option<f64>,
}

/// A `transformers` `Dinov2Config` (`model_type` `dinov2`), as a backbone
/// section names it, with its defaults for the fields a file leaves out.
/// Fields the model does not read (dropouts, initialization) are not kept.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Dinov2ConfigMirror {
    /// The section's model type: `dinov2`.
    pub model_type: String,

    /// The token width.
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,

    /// The transformer layers.
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: usize,

    /// The attention heads.
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: usize,

    /// The MLP's hidden width over the token width.
    #[serde(default = "default_mlp_ratio")]
    pub mlp_ratio: f64,

    /// The MLP's activation.
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,

    /// The layer norms' epsilon.
    #[serde(default = "default_layer_norm_eps")]
    pub layer_norm_eps: f64,

    /// The side of the square images the position table is learnt for.
    #[serde(default = "default_image_size")]
    pub image_size: usize,

    /// The side of a square patch.
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,

    /// The image channels.
    #[serde(default = "default_num_channels")]
    pub num_channels: usize,

    /// Whether the query, key and value projections have biases.
    #[serde(default = "default_true")]
    pub qkv_bias: bool,

    /// Whether the MLP is a `SwiGLU`.
    #[serde(default)]
    pub use_swiglu_ffn: bool,

    /// The stages the backbone returns: 0 the embeddings (`stem`), `i` the
    /// output of layer `i - 1`.
    #[serde(default)]
    pub out_indices: Option<Vec<usize>>,

    /// The same stages by name (`stage{i}`), where `out_indices` is absent.
    #[serde(default)]
    pub out_features: Option<Vec<String>>,

    /// Whether each returned stage goes through the final layer norm.
    #[serde(default = "default_true")]
    pub apply_layernorm: bool,
}

fn default_true() -> bool {
    true
}
fn default_patch_size() -> usize {
    14
}
fn default_reassemble_hidden_size() -> usize {
    384
}
fn default_reassemble_factors() -> Vec<f64> {
    vec![4.0, 2.0, 1.0, 0.5]
}
fn default_neck_hidden_sizes() -> Vec<usize> {
    vec![48, 96, 192, 384]
}
fn default_fusion_hidden_size() -> usize {
    64
}
fn default_head_in_index() -> i64 {
    -1
}
fn default_head_hidden_size() -> usize {
    32
}
fn default_depth_estimation_type() -> String {
    "relative".into()
}
fn default_max_depth() -> Option<f64> {
    Some(1.0)
}
fn default_hidden_size() -> usize {
    768
}
fn default_num_hidden_layers() -> usize {
    12
}
fn default_num_attention_heads() -> usize {
    12
}
fn default_mlp_ratio() -> f64 {
    4.0
}
fn default_hidden_act() -> String {
    "gelu".into()
}
fn default_layer_norm_eps() -> f64 {
    1e-6
}
fn default_image_size() -> usize {
    224
}
fn default_num_channels() -> usize {
    3
}

impl Dinov2ConfigMirror {
    /// The [`ViTContractConfig`] of this backbone: headless, a class token
    /// before the patches in the position table, layer scale, the exact
    /// `GELU`, layer norms of its epsilon.
    ///
    /// # Errors
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported),
    /// naming the field, for a section that is not `dinov2`'s, a `SwiGLU`
    /// MLP, or an activation other than `gelu`.
    pub fn vit_config(&self) -> BunsenResult<ViTContractConfig> {
        if self.model_type != "dinov2" {
            return Err(unsupported("backbone_config.model_type", &self.model_type));
        }
        if self.use_swiglu_ffn {
            return Err(unsupported("backbone_config.use_swiglu_ffn", &true));
        }
        if self.hidden_act != "gelu" {
            return Err(unsupported("backbone_config.hidden_act", &self.hidden_act));
        }
        Ok(ViTContractConfig::new(
            self.image_size,
            self.patch_size,
            self.hidden_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            0,
        )
        .with_in_channels(self.num_channels)
        .with_mlp_ratio(self.mlp_ratio)
        .with_qkv_bias(self.qkv_bias)
        .with_layer_scale(true)
        .with_norm(
            BunsenLayerNormConfig::new(0)
                .with_epsilon(self.layer_norm_eps)
                .into(),
        ))
    }

    /// The layers the backbone returns, 0-based: each of `out_indices` less
    /// one, else each of `out_features`' `stage{i}` less one, else the last
    /// layer (`transformers`' default).
    ///
    /// # Errors
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for
    /// stage 0, the embeddings, which no layer returns;
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) for an
    /// `out_features` name that is not a stage's.
    pub fn taps(&self) -> BunsenResult<Vec<usize>> {
        let stages = match (&self.out_indices, &self.out_features) {
            (Some(indices), _) => indices.clone(),
            (None, Some(features)) => features
                .iter()
                .map(|name| {
                    name.strip_prefix("stage")
                        .and_then(|i| i.parse::<usize>().ok())
                        .ok_or_else(|| {
                            BunsenError::malformed(format!(
                                "config.json: `backbone_config.out_features` names {name:?}, \
                                 not a stage"
                            ))
                        })
                })
                .collect::<BunsenResult<Vec<_>>>()?,
            (None, None) => vec![self.num_hidden_layers],
        };
        stages
            .into_iter()
            .map(|stage| {
                stage.checked_sub(1).ok_or_else(|| {
                    BunsenError::unsupported(
                        "config.json: `backbone_config.out_indices` returns stage 0, the \
                         embeddings; the backbone taps layers",
                    )
                })
            })
            .collect()
    }
}

impl DepthAnythingConfigMirror {
    /// The [`DepthAnythingContractConfig`] this `config.json` describes: the
    /// backbone's [`vit_config`](Dinov2ConfigMirror::vit_config) and
    /// [`taps`](Dinov2ConfigMirror::taps), its taps normed under
    /// `apply_layernorm`, its position table resampled to the size
    /// ([`PosEmbedResample::ToSize`], `transformers`' rule); the neck's and
    /// the head's widths; a `relative` head, or a `metric` one of its
    /// `max_depth`.
    ///
    /// # Errors
    /// As the backbone's conversions;
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported),
    /// naming the field, for a timm backbone, a head patch other than the
    /// backbone's, a head reading other than the last fusion output, or a
    /// relative head scaled by other than 1;
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) for a
    /// reassemble width other than the backbone's, a depth type other than
    /// `relative` or `metric`, or a metric head without a `max_depth`.
    pub fn depth_anything_config(&self) -> BunsenResult<DepthAnythingContractConfig> {
        let backbone = &self.backbone_config;
        if let Some(name) = &self.backbone {
            return Err(unsupported("backbone", name));
        }
        if self.use_timm_backbone {
            return Err(unsupported("use_timm_backbone", &true));
        }
        if self.patch_size != backbone.patch_size {
            return Err(unsupported("patch_size", &self.patch_size));
        }
        if self.reassemble_hidden_size != backbone.hidden_size {
            return Err(BunsenError::malformed(format!(
                "config.json: `reassemble_hidden_size` is {}, not the backbone's \
                 `hidden_size`, {}",
                self.reassemble_hidden_size, backbone.hidden_size
            )));
        }
        let last = self.neck_hidden_sizes.len() as i64 - 1;
        if self.head_in_index != -1 && self.head_in_index != last {
            return Err(unsupported("head_in_index", &self.head_in_index));
        }
        let output = match (self.depth_estimation_type.as_str(), self.max_depth) {
            ("relative", Some(1.0)) => DepthAnythingOutput::Relative,
            ("relative", scale) => return Err(unsupported("max_depth", &scale)),
            ("metric", Some(max_depth)) => DepthAnythingOutput::Metric { max_depth },
            ("metric", None) => {
                return Err(BunsenError::malformed(
                    "config.json: a `metric` head without a `max_depth`",
                ));
            }
            (other, _) => {
                return Err(BunsenError::malformed(format!(
                    "config.json: `depth_estimation_type` is {other:?}, not \"relative\" or \
                     \"metric\""
                )));
            }
        };
        Ok(DepthAnythingContractConfig::new(
            backbone.vit_config()?,
            backbone.taps()?,
            self.neck_hidden_sizes.clone(),
            self.fusion_hidden_size,
        )
        .with_reassemble_factors(self.reassemble_factors.clone())
        .with_head_hidden_size(self.head_hidden_size)
        .with_norm_taps(backbone.apply_layernorm)
        .with_pos_resample(PosEmbedResample::ToSize)
        .with_output(output))
    }
}

/// A field whose value the kit's model can't take.
fn unsupported(
    field: &str,
    value: &dyn core::fmt::Debug,
) -> BunsenError {
    BunsenError::unsupported(format!("config.json: `{field}` is {value:?}"))
}

/// The [`DepthAnythingContractConfig`] of a parsed `transformers`
/// `config.json`:
/// [`DepthAnythingConfigMirror::depth_anything_config`].
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) when its
/// `model_type` is not `depth_anything`;
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) when it does
/// not read as the mirror; as the conversion.
pub fn depth_anything_config(
    t: &TransformersConfigJson
) -> BunsenResult<DepthAnythingContractConfig> {
    t.check_str("model_type", "depth_anything")?;
    t.mirror::<DepthAnythingConfigMirror>()?
        .depth_anything_config()
}

/// [`depth_anything_config`] of a `config.json`'s text.
///
/// # Errors
/// As [`config_from_str`] and [`depth_anything_config`].
pub fn depth_anything_config_from_str(json: &str) -> BunsenResult<DepthAnythingContractConfig> {
    config_from_str(json, depth_anything_config)
}

/// [`depth_anything_config`] of the `config.json` at `path`; every error
/// names the file.
///
/// # Errors
/// As [`config_from_path`] and [`depth_anything_config`].
pub fn depth_anything_config_from_path(path: &Path) -> BunsenResult<DepthAnythingContractConfig> {
    config_from_path(path, depth_anything_config)
}
