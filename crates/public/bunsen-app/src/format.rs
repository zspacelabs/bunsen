//! `--format`: YAML or JSON.

use bunsen::errors::{
    BunsenErrorCategory,
    BunsenResult,
    ForeignResultExt,
};
use serde::Serialize;

/// `--format`.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// YAML.
    #[value(alias = "yaml")]
    Yml,

    /// JSON, unindented.
    Json,
}

impl Format {
    /// `value` in this format: YAML, or JSON on one line, each ending in a
    /// newline. `what` names the value for the error.
    ///
    /// # Errors
    /// [`Invariant`](bunsen::errors::BunsenErrorCategory::Invariant) if it does not
    /// serialize.
    pub fn render<T: Serialize>(
        self,
        value: &T,
        what: &str,
    ) -> BunsenResult<String> {
        match self {
            Format::Yml => serde_saphyr::to_string(value)
                .or_category_with(BunsenErrorCategory::Invariant, || {
                    format!("render {what} as YAML")
                }),
            Format::Json => serde_json::to_string(value)
                .map(|json| json + "\n")
                .or_category_with(BunsenErrorCategory::Invariant, || {
                    format!("render {what} as JSON")
                }),
        }
    }
}
