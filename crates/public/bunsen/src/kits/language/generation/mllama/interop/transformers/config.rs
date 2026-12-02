//! The config conversion.

use crate::{
    errors::BunsenResult,
    kits::{
        language::generation::mllama::blocks::MllamaVisionConfig,
        support::transformers::interop::TransformersConfigJson,
    },
};

/// The tile arrangements of a vision config.
#[derive(serde::Deserialize)]
struct Arrangements {
    /// `[h, w]` per arrangement; absent, `transformers`' default.
    supported_aspect_ratios: Option<Vec<[usize; 2]>>,
}

/// The [`MllamaVisionConfig`] of a `transformers` Mllama `config.json`'s
/// `vision_config` section.
///
/// The sizes, the layer counts, the tiles and their arrangements' count, the
/// intermediate layers and the norm epsilon come from the section, at
/// `MllamaVisionConfig`'s defaults where it is silent (3 channels, 4 tiles in
/// 8 arrangements, an epsilon of 1e-5). What bunsen's model fixes is
/// checked: `model_type` `mllama_vision_model`, GELU, and an output width
/// (`vision_output_dim`) the layers make.
///
/// # Errors
/// [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource),
/// naming the field, when the section lacks one or does not parse;
/// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported), naming the
/// field and its value, for a model bunsen's Mllama is not.
pub fn mllama_vision_config(t: &TransformersConfigJson) -> BunsenResult<MllamaVisionConfig> {
    t.expect_str("model_type", "mllama_vision_model")?;
    t.expect_str("hidden_act", "gelu")?;
    let arrangements = t
        .mirror::<Arrangements>()?
        .supported_aspect_ratios
        .map_or(8, |a| a.len());
    let config = MllamaVisionConfig::new(
        t.usize("hidden_size")?,
        t.usize("attention_heads")?,
        t.usize("intermediate_size")?,
        t.usize("num_hidden_layers")?,
        t.usize("num_global_layers")?,
        t.usize("image_size")?,
        t.usize("patch_size")?,
        t.usizes_opt("intermediate_layers_indices")?
            .unwrap_or_else(|| vec![3, 7, 15, 23, 30]),
    )
    .with_n_channels(t.usize_opt("num_channels")?.unwrap_or(3))
    .with_max_tiles(t.usize_opt("max_num_tiles")?.unwrap_or(4))
    .with_n_aspect_ratios(arrangements)
    .with_norm_eps(t.f64_opt("norm_eps")?.unwrap_or(1e-5));
    if let Some(out) = t.usize_opt("vision_output_dim")? {
        t.expect_eq("vision_output_dim", out, config.d_output())?;
    }
    Ok(config)
}
