//! The decoder fields a `transformers` config section shares.

use super::TransformersConfigJson;
use crate::{
    blocks::transformers::mixers::HybridMixerKind,
    errors::{
        BunsenError,
        BunsenResult,
    },
};

/// What a `transformers` decoder stack's config section says, in the
/// spellings its families use: a whole `config.json` of a causal LM, or the
/// `text_config` / `audio_config` section of a model with one.
///
/// A kit reads its sections through [`read`](Self::read), then checks what
/// its model fixes (`model_type`, the activation, biases, a window) with
/// [`TransformersConfigJson::expect_eq`] on the same section, which names the
/// field in its error. The rotary base and scaling are
/// [`TransformersConfigJson::rope`]'s, the one reader of those keys.
#[derive(Clone, Debug, PartialEq)]
pub struct TransformersDecoderSection {
    /// `hidden_size`.
    pub hidden_size: usize,

    /// `num_hidden_layers`.
    pub num_hidden_layers: usize,

    /// `num_attention_heads`.
    pub num_attention_heads: usize,

    /// `num_key_value_heads`; `num_attention_heads` when absent, as
    /// `transformers` defaults it.
    pub num_key_value_heads: usize,

    /// `head_dim`; `hidden_size / num_attention_heads` when absent, as
    /// `transformers` defaults it.
    pub head_dim: usize,

    /// `intermediate_size`: the dense feed-forward's width. A mixture of
    /// experts' section (one with `num_experts`) may leave it out, every
    /// layer sparse: then 0.
    pub intermediate_size: usize,

    /// `rms_norm_eps`; `None` when absent. A kit defaults it as its
    /// `transformers` config class does, or requires it
    /// ([`required_rms_norm_eps`](Self::required_rms_norm_eps)).
    pub rms_norm_eps: Option<f64>,

    /// `hidden_act`.
    pub hidden_act: String,

    /// `attention_bias`; `false` when absent.
    pub attention_bias: bool,

    /// The attention window: `sliding_window`, unless `use_sliding_window`
    /// is `false`; `None` when absent.
    pub sliding_window: Option<usize>,

    /// `layer_types`, each layer's attention kind, when the section lists
    /// them.
    pub layer_types: Option<Vec<String>>,
}

/// A hybrid stack's `layer_types` entry for a linear-attention layer.
const LINEAR_ATTENTION: &str = "linear_attention";

/// A hybrid stack's `layer_types` entry for a full-attention layer.
const FULL_ATTENTION: &str = "full_attention";

impl TransformersDecoderSection {
    /// Reads `section`.
    ///
    /// # Errors
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed),
    /// naming the field, when the section lacks a required one or one does
    /// not parse.
    pub fn read(section: &TransformersConfigJson) -> BunsenResult<Self> {
        let hidden_size = section.usize("hidden_size")?;
        let num_attention_heads = section.usize("num_attention_heads")?;
        let sliding_window = if section.bool_or("use_sliding_window", true)? {
            section.usize_opt("sliding_window")?
        } else {
            None
        };
        Ok(Self {
            hidden_size,
            num_hidden_layers: section.usize("num_hidden_layers")?,
            num_attention_heads,
            num_key_value_heads: section
                .usize_opt("num_key_value_heads")?
                .unwrap_or(num_attention_heads),
            head_dim: section
                .usize_opt("head_dim")?
                .unwrap_or(hidden_size / num_attention_heads.max(1)),
            intermediate_size: match section.usize_opt("num_experts")? {
                Some(_) => section.usize_opt("intermediate_size")?.unwrap_or(0),
                None => section.usize("intermediate_size")?,
            },
            rms_norm_eps: section.f64_opt("rms_norm_eps")?,
            hidden_act: section.str("hidden_act")?.to_string(),
            attention_bias: section.bool_or("attention_bias", false)?,
            sliding_window,
            layer_types: section.strs_opt("layer_types")?,
        })
    }

    /// [`rms_norm_eps`](Self::rms_norm_eps), for a kit whose model requires
    /// the section to state it; `section` is the one this was
    /// [`read`](Self::read) from.
    ///
    /// # Errors
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed), naming
    /// the field, when the section leaves it out.
    pub fn required_rms_norm_eps(
        &self,
        section: &TransformersConfigJson,
    ) -> BunsenResult<f64> {
        self.rms_norm_eps
            .map_or_else(|| section.f64("rms_norm_eps"), Ok)
    }

    /// A hybrid stack's layer kinds, from [`layer_types`](Self::layer_types):
    /// [`HybridMixerKind::Linear`] for each `"linear_attention"` entry,
    /// [`HybridMixerKind::Full`] for each `"full_attention"` one; `None` when
    /// the section lists no types, and the kit's own pattern applies.
    /// `section` is the one this was [`read`](Self::read) from.
    ///
    /// # Errors
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported),
    /// naming `layer_types.len`, when the list's length is not
    /// `num_hidden_layers`, or naming the entry, for another layer type.
    pub fn hybrid_kinds(
        &self,
        section: &TransformersConfigJson,
    ) -> BunsenResult<Option<Vec<HybridMixerKind>>> {
        let Some(types) = &self.layer_types else {
            return Ok(None);
        };
        section.expect_eq("layer_types.len", types.len(), self.num_hidden_layers)?;
        types
            .iter()
            .map(|kind| match kind.as_str() {
                LINEAR_ATTENTION => Ok(HybridMixerKind::Linear),
                FULL_ATTENTION => Ok(HybridMixerKind::Full),
                other => Err(BunsenError::unsupported(format!(
                    "config.json: a layer type of {other:?}"
                ))),
            })
            .collect::<BunsenResult<_>>()
            .map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::testing::ErrorMatcher;

    fn read(json: &str) -> BunsenResult<TransformersDecoderSection> {
        TransformersDecoderSection::read(&TransformersConfigJson::parse(json).unwrap())
    }

    const QWEN3: &str = r#"{
        "hidden_size": 1024, "num_hidden_layers": 28, "num_attention_heads": 16,
        "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 3072,
        "rms_norm_eps": 1e-6, "rope_theta": 1000000, "rope_scaling": null,
        "hidden_act": "silu", "attention_bias": false,
        "use_sliding_window": false, "sliding_window": null, "max_window_layers": 28
    }"#;

    /// A Qwen3 `config.json`: every field as written, no window.
    #[test]
    fn test_read_qwen3() {
        assert_eq!(
            read(QWEN3).unwrap(),
            TransformersDecoderSection {
                hidden_size: 1024,
                num_hidden_layers: 28,
                num_attention_heads: 16,
                num_key_value_heads: 8,
                head_dim: 128,
                intermediate_size: 3072,
                rms_norm_eps: Some(1e-6),
                hidden_act: "silu".to_string(),
                attention_bias: false,
                sliding_window: None,
                layer_types: None,
            }
        );
    }

    /// The newer spellings: a window with no `use_sliding_window`,
    /// `layer_types`; and `transformers`' defaults for the key/value heads and
    /// the head width.
    #[test]
    fn test_read_newer_spellings_and_defaults() {
        let d = read(
            r#"{
            "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
            "intermediate_size": 64, "rms_norm_eps": 1e-5, "hidden_act": "silu",
            "rope_parameters": {"rope_theta": 1e6, "rope_type": "default"},
            "sliding_window": 5, "layer_types": ["sliding_attention", "full_attention"]
        }"#,
        )
        .unwrap();
        assert_eq!(d.num_key_value_heads, 4);
        assert_eq!(d.head_dim, 8);
        assert_eq!(d.sliding_window, Some(5));
        assert_eq!(
            d.layer_types.as_deref(),
            Some(
                &[
                    "sliding_attention".to_string(),
                    "full_attention".to_string()
                ][..]
            )
        );
    }

    /// A minimal section's JSON, with `extra` fields.
    fn base(extra: &str) -> String {
        format!(
            r#"{{"hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2,
                "intermediate_size": 16, "rms_norm_eps": 1e-6, "hidden_act": "silu",
                {extra}}}"#
        )
    }

    /// An absent `rms_norm_eps` is `None`; a kit that requires it gets an
    /// error naming the field, with the section's path.
    #[test]
    fn test_read_rms_norm_eps() {
        let stated = TransformersConfigJson::parse(&base(r#""x": 0"#)).unwrap();
        let d = TransformersDecoderSection::read(&stated).unwrap();
        assert_eq!(d.required_rms_norm_eps(&stated).unwrap(), 1e-6);

        let file = TransformersConfigJson::parse(&format!(
            r#"{{"text_config": {}}}"#,
            base(r#""x": 0"#).replace(r#""rms_norm_eps": 1e-6,"#, "")
        ))
        .unwrap();
        let text = file.section("text_config").unwrap();
        let d = TransformersDecoderSection::read(&text).unwrap();
        assert_eq!(d.rms_norm_eps, None);
        ErrorMatcher::malformed()
            .message_contains("text_config.rms_norm_eps")
            .assert_err(&d.required_rms_norm_eps(&text));
    }

    /// `layer_types` read as a hybrid stack's kinds; none listed is `None`;
    /// a list of another length, or another type, is refused.
    #[test]
    fn test_hybrid_kinds() {
        let kinds = |extra: &str| {
            let section = TransformersConfigJson::parse(&base(extra)).unwrap();
            TransformersDecoderSection::read(&section)
                .unwrap()
                .hybrid_kinds(&section)
        };
        assert_eq!(kinds(r#""x": 0"#).unwrap(), None);
        assert_eq!(
            kinds(r#""layer_types": ["linear_attention"]"#).unwrap(),
            Some(vec![HybridMixerKind::Linear])
        );
        assert_eq!(
            kinds(r#""layer_types": ["full_attention"]"#).unwrap(),
            Some(vec![HybridMixerKind::Full])
        );
        ErrorMatcher::unsupported()
            .message_contains("layer_types.len")
            .assert_err(&kinds(
                r#""layer_types": ["linear_attention", "full_attention"]"#,
            ));
        ErrorMatcher::unsupported()
            .message_contains("sliding_attention")
            .assert_err(&kinds(r#""layer_types": ["sliding_attention"]"#));
    }

    /// `use_sliding_window: false` drops a window the section states.
    #[test]
    fn test_read_window_switch() {
        let d = read(&base(
            r#""use_sliding_window": false, "sliding_window": 4096"#,
        ))
        .unwrap();
        assert_eq!(d.sliding_window, None);
    }

    /// A missing size names its field.
    #[test]
    fn test_read_missing_field() {
        ErrorMatcher::malformed()
            .message_contains("intermediate_size")
            .assert_err(&read(
                r#"{"hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2,
                    "rms_norm_eps": 1e-6, "hidden_act": "silu"}"#,
            ));
    }
}
