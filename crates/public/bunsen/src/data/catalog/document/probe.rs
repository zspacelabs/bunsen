//! [`ProbeSpec`]: one probe of a build's files, as a catalog states it.

use alloc::{
    string::String,
    vec::Vec,
};

use serde::{
    Deserialize,
    Deserializer,
    Serialize,
    de::Error,
};

/// One probe of a pretrained's files: a named reader of one of its files,
/// and where what it finds goes.
///
/// A template class states its builds' probes (`$probes`), and a source
/// build may state its own; the catalog's builder runs them when it builds
/// the layer, and keeps a class's for the builds a tool probes later.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProbeSpec {
    /// The probe, by name: `generation_config`, say.
    #[serde(rename = "$probe")]
    pub probe: String,

    /// The resource slot of the file it reads.
    #[serde(rename = "$resource")]
    pub slot: String,

    /// Where its patch goes: `base`, the set's common patch, or presets by
    /// name. At least one.
    #[serde(rename = "$into", deserialize_with = "places")]
    pub into: Vec<String>,

    /// The token it reads, for a probe that reads one by name (the
    /// `tokenizer_config` probe's added token: `<end_of_turn>`, say); `None`,
    /// the probe's own.
    #[serde(rename = "$token", default, skip_serializing_if = "Option::is_none")]
    pub token: Option<String>,
}

/// `$into`: a list that names at least one place.
fn places<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<String>, D::Error> {
    let into = Vec::<String>::deserialize(deserializer)?;
    if into.is_empty() {
        return Err(D::Error::custom("`$into` names at least one place"));
    }
    Ok(into)
}
