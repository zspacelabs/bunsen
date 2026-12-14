//! The config conversion.

use std::path::Path;

use crate::{
    errors::BunsenResult,
    kits::{
        language::generation::{
            llama::{
                LlamaContractConfig,
                interop::transformers::LLAMA_DEFAULT_ROPE_THETA,
            },
            mllama::{
                blocks::{
                    MllamaConfig,
                    MllamaVisionConfig,
                    MllamaVisionMeta,
                },
                processor::MllamaImageProcessorConfig,
            },
        },
        support::transformers::interop::{
            TransformersConfigJson,
            config_from_path,
            config_from_str,
        },
    },
};

/// The [`MllamaConfig`] of a `transformers` `MllamaForConditionalGeneration`
/// `config.json`: as [`mllama_config`] over the whole file.
///
/// # Errors
/// As [`config_from_str`] and [`mllama_config`].
pub fn mllama_config_from_str(json: &str) -> BunsenResult<MllamaConfig> {
    config_from_str(json, mllama_config)
}

/// [`mllama_config_from_str`] of the `config.json` at `path`; every error
/// names the file.
///
/// # Errors
/// As [`config_from_path`] and [`mllama_config`].
pub fn mllama_config_from_path(path: &Path) -> BunsenResult<MllamaConfig> {
    config_from_path(path, mllama_config)
}

/// The [`MllamaConfig`] of a `transformers` Mllama config: its
/// `vision_config` ([`mllama_vision_config`]), its `text_config`
/// ([`mllama_text_config`]) and its cross-attention layers, and its
/// `image_token_index`.
///
/// # Errors
/// As [`mllama_vision_config`] and [`mllama_text_config`];
/// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported) for another
/// `model_type`.
pub fn mllama_config(t: &TransformersConfigJson) -> BunsenResult<MllamaConfig> {
    t.expect_str("model_type", "mllama")?;
    let text = t.section("text_config")?;
    Ok(MllamaConfig::new(
        mllama_vision_config(&t.section("vision_config")?)?,
        mllama_text_config(&text)?,
        text.usizes_opt("cross_attention_layers")?
            .unwrap_or_else(|| vec![3, 8, 13, 18, 23, 28, 33, 38]),
        t.usize("image_token_index")?,
    ))
}

/// The text decoder of a `transformers` Mllama config's `text_config`, as a
/// [`LlamaContractConfig`]: the sizes (the head width `hidden_size /
/// num_attention_heads`, as `MllamaTextSelfAttention` has it), the norm
/// epsilon, the rotary base and scaling, and whether the head is tied. What
/// bunsen's model fixes is checked: `model_type` `mllama_text_model`, and
/// `SiLU`.
///
/// # Errors
/// [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource),
/// naming the field, when the section lacks one or does not parse;
/// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported), naming the
/// field and its value, for a model bunsen's Mllama is not.
pub fn mllama_text_config(t: &TransformersConfigJson) -> BunsenResult<LlamaContractConfig> {
    t.expect_str("model_type", "mllama_text_model")?;
    t.expect_str("hidden_act", "silu")?;
    let (theta, scaling) = t.rope(None, Some(LLAMA_DEFAULT_ROPE_THETA))?;
    let hidden = t.usize("hidden_size")?;
    let heads = t.usize("num_attention_heads")?;
    Ok(LlamaContractConfig::new(
        t.usize("vocab_size")?,
        hidden,
        t.usize("num_hidden_layers")?,
        heads,
        t.usize_opt("num_key_value_heads")?.unwrap_or(heads),
        hidden / heads.max(1),
        t.usize("intermediate_size")?,
    )
    .with_rms_eps(t.f64_opt("rms_norm_eps")?.unwrap_or(1e-6))
    .with_rope_theta(theta)
    .with_rope_scaling(scaling)
    .with_tied_head(t.bool_or("tie_word_embeddings", false)?))
}

/// The image processor's settings in a `preprocessor_config.json`.
#[derive(serde::Deserialize)]
struct PreprocessorMirror {
    /// The tile's size.
    size: TileSize,
    /// The tiles an image is cut into, at most.
    max_image_tiles: Option<usize>,
    /// The scale on a pixel's 8-bit values.
    rescale_factor: Option<f64>,
    /// Each channel's mean.
    image_mean: Option<[f64; 3]>,
    /// Each channel's standard deviation.
    image_std: Option<[f64; 3]>,
    /// The resampling filter, as `PIL` numbers it.
    resample: Option<u64>,
}

/// A `preprocessor_config.json`'s `size`.
#[derive(serde::Deserialize)]
struct TileSize {
    /// The tile's height.
    height: usize,
    /// The tile's width.
    width: usize,
}

/// The [`MllamaImageProcessorConfig`] of a `transformers`
/// `preprocessor_config.json`: its tile size, its tiles, its rescale factor,
/// mean and standard deviation, at the processor's defaults where it is
/// silent. What bunsen's processor fixes is checked: `image_processor_type`
/// `MllamaImageProcessor`, square tiles, and bilinear resampling (`resample:
/// 2`), each step done (`do_resize`, `do_pad`, `do_rescale`,
/// `do_normalize`, `do_convert_rgb`, where it names them).
///
/// # Errors
/// [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource),
/// naming the field, when the file lacks one or does not parse;
/// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported), naming the
/// field and its value, for a processor bunsen's is not.
pub fn mllama_image_processor_config(
    t: &TransformersConfigJson
) -> BunsenResult<MllamaImageProcessorConfig> {
    t.expect_str("image_processor_type", "MllamaImageProcessor")?;
    for step in [
        "do_resize",
        "do_pad",
        "do_rescale",
        "do_normalize",
        "do_convert_rgb",
    ] {
        t.expect_eq(step, t.bool_or(step, true)?, true)?;
    }
    let m = t.mirror::<PreprocessorMirror>()?;
    t.expect_eq("size.width", m.size.width, m.size.height)?;
    t.expect_eq("resample", m.resample.unwrap_or(2), 2)?;
    let defaults = MllamaImageProcessorConfig::new();
    Ok(MllamaImageProcessorConfig::new()
        .with_tile_size(m.size.height)
        .with_max_tiles(m.max_image_tiles.unwrap_or(defaults.max_tiles))
        .with_rescale_factor(m.rescale_factor.unwrap_or(defaults.rescale_factor))
        .with_image_mean(m.image_mean.unwrap_or(defaults.image_mean))
        .with_image_std(m.image_std.unwrap_or(defaults.image_std)))
}

/// [`mllama_image_processor_config`] of the `preprocessor_config.json` at
/// `path`; every error names the file.
///
/// # Errors
/// As [`config_from_path`] and [`mllama_image_processor_config`].
pub fn mllama_image_processor_config_from_path(
    path: &Path
) -> BunsenResult<MllamaImageProcessorConfig> {
    config_from_path(path, mllama_image_processor_config)
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        support::testing::testdata,
    };

    /// Llama 3.2 Vision Instruct's `preprocessor_config.json`, as the Hub
    /// has it.
    const INSTRUCT: &str = r#"{
  "do_convert_rgb": true, "do_normalize": true, "do_pad": true, "do_rescale": true,
  "do_resize": true,
  "image_mean": [0.48145466, 0.4578275, 0.40821073],
  "image_processor_type": "MllamaImageProcessor",
  "image_std": [0.26862954, 0.26130258, 0.27577711],
  "max_image_tiles": 4, "resample": 2, "rescale_factor": 0.00392156862745098,
  "size": {"height": 560, "width": 560}
}"#;

    /// The Instruct row's processor is the defaults; the pretrained row's
    /// tiles are 448 pixels; a bicubic one is refused.
    #[test]
    fn test_image_processor_config() {
        let parse = |json: &str| config_from_str(json, mllama_image_processor_config);
        let c = parse(INSTRUCT).unwrap();
        assert_eq!((c.tile_size, c.max_tiles), (560, 4));
        assert_eq!(c.image_mean, MllamaImageProcessorConfig::new().image_mean);
        let base = parse(&INSTRUCT.replace("560", "448")).unwrap();
        assert_eq!(base.tile_size, 448);
        ErrorMatcher::unsupported()
            .message_contains("resample")
            .assert_err(&parse(
                &INSTRUCT.replace("\"resample\": 2", "\"resample\": 3"),
            ));
    }

    /// The rows' `config.json`s convert.
    #[test]
    fn test_row_configs() {
        for (row, tokens) in [
            ("llama-3.2-11b-vision", 1025),
            ("llama-3.2-11b-vision-instruct", 1601),
        ] {
            let c =
                mllama_config_from_path(&testdata!(format!("mllama/{row}.config.json"))).unwrap();
            assert_eq!(c.vision.n_tokens(), tokens, "{row}");
            assert_eq!(c.cross_layers, [3, 8, 13, 18, 23, 28, 33, 38], "{row}");
            assert_eq!(c.image_token, 128_256, "{row}");
        }
    }
}
