//! A `config.json`'s rotary base and scaling.
use super::TransformersConfigJson;
use crate::{
    blocks::transformers::embedding::RopeScaling,
    errors::{
        BunsenError,
        BunsenResult,
    },
};

impl TransformersConfigJson {
    /// A rotary table's base and scaling: from `rope_parameters` (its `kind`
    /// entry, for a model with a table per layer kind), else `rope_theta`
    /// and `rope_scaling`. `default_theta` is the base when neither names
    /// one, as a model's `transformers` config defaults it (Llama 2's
    /// `config.json` predates `rope_theta`); `None` requires one.
    ///
    /// The scaling's `rope_type` (the older `type`) is `default`, `linear`
    /// ([`RopeScaling::Linear`]), `llama3` ([`RopeScaling::NtkByParts`]) or
    /// `yarn` ([`RopeScaling::Yarn`], at `transformers`' defaults where the
    /// file is silent: `factor` the ratio of `max_position_embeddings` to
    /// `original_max_position_embeddings`, `beta_fast` 32, `beta_slow` 1,
    /// truncated, and the attention factor `attention_factor`, else
    /// `DeepSeek`'s `mscale` over `mscale_all_dim`, else
    /// [`RopeScaling::yarn_mscale`] of the factor).
    ///
    /// # Errors
    /// [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource)
    /// naming a field that is missing or does not parse;
    /// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported) for
    /// another rope type.
    pub fn rope(
        &self,
        kind: Option<&str>,
        default_theta: Option<f64>,
    ) -> BunsenResult<(f64, RopeScaling)> {
        let params = match (self.section_opt("rope_parameters")?, kind) {
            (Some(rope), Some(kind)) if rope.section_opt(kind)?.is_some() => {
                Some(rope.section(kind)?)
            }
            (Some(rope), None) => Some(rope),
            (Some(rope), Some(_)) if rope.f64_opt("rope_theta")?.is_some() => Some(rope),
            _ => None,
        };
        let (theta, scaling) = match &params {
            Some(p) => (p.f64("rope_theta")?, Some(p.clone())),
            None => (
                match default_theta {
                    Some(theta) => self.f64_opt("rope_theta")?.unwrap_or(theta),
                    None => self.f64("rope_theta")?,
                },
                self.section_opt("rope_scaling")?,
            ),
        };
        let scaling = match scaling {
            None => RopeScaling::None,
            Some(s) => s.rope_scaling(self.usize_opt("max_position_embeddings")?)?,
        };
        Ok((theta, scaling))
    }

    /// This section read as a rotary scaling: `rope_parameters`, or
    /// `rope_scaling`; `max_positions` is the config's
    /// `max_position_embeddings`, which `YaRN`'s factor defaults from.
    fn rope_scaling(
        &self,
        max_positions: Option<usize>,
    ) -> BunsenResult<RopeScaling> {
        let kind = match self.str_opt("rope_type")? {
            Some(kind) => kind,
            None => self.str_opt("type")?.unwrap_or("default"),
        };
        Ok(match kind {
            "default" => RopeScaling::None,
            "linear" => RopeScaling::Linear {
                factor: self.f64("factor")?,
            },
            "llama3" => RopeScaling::NtkByParts {
                factor: self.f64("factor")?,
                low_freq_factor: self.f64("low_freq_factor")?,
                high_freq_factor: self.f64("high_freq_factor")?,
                original_context: self.usize("original_max_position_embeddings")?,
            },
            "yarn" => {
                let original_context = self.usize("original_max_position_embeddings")?;
                let factor = match (self.f64_opt("factor")?, max_positions) {
                    (Some(factor), _) => factor,
                    (None, Some(max)) => max as f64 / original_context as f64,
                    (None, None) => self.f64("factor")?,
                };
                let nonzero = |name: &str| -> BunsenResult<Option<f64>> {
                    Ok(self.f64_opt(name)?.filter(|v| *v != 0.0))
                };
                let attention_factor = match (
                    self.f64_opt("attention_factor")?,
                    nonzero("mscale")?,
                    nonzero("mscale_all_dim")?,
                ) {
                    (Some(given), _, _) => given,
                    (None, Some(m), Some(all)) => {
                        RopeScaling::yarn_mscale(factor, m) / RopeScaling::yarn_mscale(factor, all)
                    }
                    _ => RopeScaling::yarn_mscale(factor, 1.0),
                };
                RopeScaling::Yarn {
                    factor,
                    original_context,
                    beta_fast: nonzero("beta_fast")?.unwrap_or(32.0),
                    beta_slow: nonzero("beta_slow")?.unwrap_or(1.0),
                    truncate: self.bool_or("truncate", true)?,
                    attention_factor,
                }
            }
            other => {
                return Err(BunsenError::unsupported(format!(
                    "config.json: a rope type of {other:?}; bunsen reads `default`, `linear`, \
                     `llama3` and `yarn`"
                )));
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::testing::ErrorMatcher;

    fn rope(
        json: &str,
        kind: Option<&str>,
    ) -> BunsenResult<(f64, RopeScaling)> {
        TransformersConfigJson::parse(json)
            .unwrap()
            .rope(kind, None)
    }

    /// A default base stands in for an absent `rope_theta`, beside a
    /// `rope_scaling` or none (Llama 2's `"rope_scaling": null`), and only
    /// then; without a default, an absent base is `InvalidResource`.
    #[test]
    fn test_default_theta() {
        let read = |json: &str| {
            TransformersConfigJson::parse(json)
                .unwrap()
                .rope(None, Some(10_000.0))
                .unwrap()
        };
        assert_eq!(
            read(r#"{"rope_scaling": null}"#),
            (10_000.0, RopeScaling::None)
        );
        assert_eq!(
            read(r#"{"rope_scaling": {"type": "linear", "factor": 4.0}}"#),
            (10_000.0, RopeScaling::Linear { factor: 4.0 })
        );
        assert_eq!(read(r#"{"rope_theta": 5e5}"#).0, 5e5);
        ErrorMatcher::invalid_resource()
            .message_contains("rope_theta")
            .assert_err(&rope(r#"{"rope_scaling": null}"#, None));
    }

    /// Llama 3.1's `rope_scaling`, as its `config.json` writes it, beside a
    /// top-level `rope_theta`; the same in `transformers` 5's
    /// `rope_parameters`.
    #[test]
    fn test_llama3() {
        let llama3 = RopeScaling::NtkByParts {
            factor: 8.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_context: 8192,
        };
        let scaling = r#""factor": 8.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8192, "rope_type": "llama3""#;
        assert_eq!(
            rope(
                &format!(r#"{{"rope_theta": 500000.0, "rope_scaling": {{{scaling}}}}}"#),
                None
            )
            .unwrap(),
            (500_000.0, llama3)
        );
        assert_eq!(
            rope(
                &format!(r#"{{"rope_parameters": {{"rope_theta": 500000.0, {scaling}}}}}"#),
                None
            )
            .unwrap(),
            (500_000.0, llama3)
        );
        ErrorMatcher::invalid_resource()
            .message_contains("original_max_position_embeddings")
            .assert_err(&rope(
                r#"{"rope_theta": 1.0, "rope_scaling": {"rope_type": "llama3", "factor": 8.0,
                    "low_freq_factor": 1.0, "high_freq_factor": 4.0}}"#,
                None,
            ));
    }

    /// No scaling, the older `type` key, a table per layer kind, and an
    /// unread rope type.
    #[test]
    fn test_kinds_and_forms() {
        assert_eq!(
            rope(r#"{"rope_theta": 10000.0}"#, None).unwrap(),
            (10_000.0, RopeScaling::None)
        );
        assert_eq!(
            rope(
                r#"{"rope_theta": 1.0, "rope_scaling": {"type": "linear", "factor": 2.0}}"#,
                None
            )
            .unwrap(),
            (1.0, RopeScaling::Linear { factor: 2.0 })
        );
        let per_kind = r#"{"rope_parameters": {
            "full_attention": {"rope_theta": 1e6, "rope_type": "linear", "factor": 8.0},
            "sliding_attention": {"rope_theta": 1e4, "rope_type": "default"}}}"#;
        assert_eq!(
            rope(per_kind, Some("full_attention")).unwrap(),
            (1e6, RopeScaling::Linear { factor: 8.0 })
        );
        assert_eq!(
            rope(per_kind, Some("sliding_attention")).unwrap(),
            (1e4, RopeScaling::None)
        );
        ErrorMatcher::unsupported()
            .message_contains("\"dynamic\"")
            .assert_err(&rope(
                r#"{"rope_theta": 1.0, "rope_scaling": {"rope_type": "dynamic", "factor": 4.0}}"#,
                None,
            ));
    }

    /// `YaRN` as Qwen3's model cards turn it on (`transformers`' defaults
    /// for the rest), as gpt-oss writes it (its betas, untruncated), with
    /// the factor left to `max_position_embeddings`, and under `DeepSeek`'s
    /// `mscale`; a given `attention_factor` wins over both.
    #[test]
    fn test_yarn() {
        assert_eq!(
            rope(
                r#"{"rope_theta": 1e6, "rope_scaling": {"rope_type": "yarn", "factor": 4.0,
                    "original_max_position_embeddings": 32768}}"#,
                None
            )
            .unwrap(),
            (1e6, RopeScaling::yarn(4.0, 32768))
        );
        assert_eq!(
            rope(
                r#"{"rope_parameters": {"rope_type": "yarn", "rope_theta": 150000, "factor": 32.0,
                    "original_max_position_embeddings": 4096, "beta_fast": 32.0, "beta_slow": 1.0,
                    "truncate": false}}"#,
                None
            )
            .unwrap()
            .1,
            RopeScaling::Yarn {
                factor: 32.0,
                original_context: 4096,
                beta_fast: 32.0,
                beta_slow: 1.0,
                truncate: false,
                attention_factor: RopeScaling::yarn_mscale(32.0, 1.0),
            }
        );
        assert_eq!(
            rope(
                r#"{"rope_theta": 1e4, "max_position_embeddings": 4096, "rope_scaling":
                    {"rope_type": "yarn", "original_max_position_embeddings": 1024}}"#,
                None
            )
            .unwrap()
            .1,
            RopeScaling::yarn(4.0, 1024)
        );
        let mscale = r#"{"rope_theta": 1e4, "rope_scaling": {"rope_type": "yarn", "factor": 40.0,
            "original_max_position_embeddings": 4096, "mscale": 0.707, "mscale_all_dim": 1.0"#;
        assert_eq!(
            rope(&format!("{mscale}}}}}"), None)
                .unwrap()
                .1
                .attention_factor(),
            RopeScaling::yarn_mscale(40.0, 0.707) / RopeScaling::yarn_mscale(40.0, 1.0)
        );
        assert_eq!(
            rope(&format!(r#"{mscale}, "attention_factor": 1.5}}}}"#), None)
                .unwrap()
                .1
                .attention_factor(),
            1.5
        );
    }
}
