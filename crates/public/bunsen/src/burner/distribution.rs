//! # [`Distribution`] Utility Module
//!
//! `burn`'s [`Distribution`] does not implement [`ModuleDisplay`], so a config
//! or module that holds one cannot pass it to [`Content::add`] in its display.
//! [`DistributionDisplayAdapter`] wraps one so it can, rendering it as
//! `Distribution::Normal { mean, std }` and the like.

use burn::{
    module::{
        Content,
        ModuleDisplay,
        ModuleDisplayDefault,
    },
    tensor::Distribution,
};

/// Adapter to display a [`Distribution`] in a module.
///
/// This exists to allow [`Distribution`] to be included in formatted
/// [`ModuleDisplay`] implementations. In the crate,
/// [`NoiseOptions`](crate::ops::noise::NoiseOptions)'s display uses it for its
/// `distribution` field.
///
/// # Example
/// ```rust,ignore
/// #[derive(Debug, Clone)]
/// pub struct NoiseOptions {
///     /// The noise distribution.
///     pub distribution: Distribution,
///
///     /// The noise clip range.
///     pub clamp: Option<ClampOptions>,
/// }
///
/// impl ModuleDisplay for crate::ops::noise::NoiseOptions {}
/// impl ModuleDisplayDefault for crate::ops::noise::NoiseOptions {
///     fn content(
///         &self,
///         content: Content,
///     ) -> Option<Content> {
///         Some(
///             content
///                 .add(
///                     "distribution",
///                     &DistributionDisplayAdapter::new(self.distribution),
///                 )
///                 .add("clamp", &self.clamp),
///         )
///     }
/// }
/// ```
pub struct DistributionDisplayAdapter(Distribution);

impl DistributionDisplayAdapter {
    /// Creates a new [`DistributionDisplayAdapter`].
    pub fn new(distribution: Distribution) -> Self {
        Self(distribution)
    }
}

impl ModuleDisplay for DistributionDisplayAdapter {}

impl ModuleDisplayDefault for DistributionDisplayAdapter {
    fn content(
        &self,
        content: Content,
    ) -> Option<Content> {
        Some(match self.0 {
            Distribution::Default => content.set_top_level_type("Distribution::Default"),
            Distribution::Bernoulli(p) => content
                .set_top_level_type("Distribution::Bernoulli")
                .add("p", &p),
            Distribution::Uniform(low, high) => content
                .set_top_level_type("Distribution::Uniform")
                .add("low", &low)
                .add("high", &high),
            Distribution::Normal(mean, std) => content
                .set_top_level_type("Distribution::Normal")
                .add("mean", &mean)
                .add("std", &std),
        })
    }
}

#[cfg(test)]
mod tests {
    use burn::module::DisplaySettings;

    use super::*;
    /// `DistributionDisplayAdapter` displays each `Distribution` variant by
    /// name, with its parameters as named fields.
    #[test]
    fn test_distribution_display_adapter() {
        let settings = DisplaySettings::default();

        assert_eq!(
            DistributionDisplayAdapter(Distribution::Default).format(settings.clone()),
            "Distribution::Default",
        );

        assert_eq!(
            DistributionDisplayAdapter(Distribution::Bernoulli(0.5)).format(settings.clone()),
            indoc::indoc! {r#"
                Distribution::Bernoulli {
                  p: 0.5
                }"#}
        );

        assert_eq!(
            DistributionDisplayAdapter(Distribution::Uniform(0.0, 1.0)).format(settings.clone()),
            indoc::indoc! {r#"
                Distribution::Uniform {
                  low: 0
                  high: 1
                }"#}
        );

        assert_eq!(
            DistributionDisplayAdapter(Distribution::Normal(0.0, 1.0)).format(settings.clone()),
            indoc::indoc! {r#"
                Distribution::Normal {
                  mean: 0
                  std: 1
                }"#}
        );
    }
}
