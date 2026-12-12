//! [`ProbeArgs`]: the flags of every area's `probe`, and the run they share.

use std::path::PathBuf;

use bunsen::{
    data::catalog::{
        BunsenCatalog,
        process_stack,
    },
    errors::{
        BunsenError,
        BunsenResult,
        sys_at,
    },
    kits::support::pretrained::catalog_build::{
        HttpRemote,
        HubProbe,
        HubProbeRequest,
    },
};
use bunsen_app::logging::{
    LevelFilter,
    LogArgs,
    LogPolicy,
};

/// A probe's flags: the repo, and what the build needs that the repo's files
/// don't say.
#[derive(clap::Args, Debug)]
pub struct ProbeArgs {
    /// The log levels.
    #[clap(flatten)]
    pub logging: LogArgs,

    /// The repo, as `hf:org/repo`.
    pub repo: String,

    /// The revision: a branch, tag or commit.
    ///
    /// The build is pinned at the commit it is.
    #[arg(long, default_value = "main")]
    pub revision: String,

    /// The build's template class, by its full name.
    ///
    /// Its tags are the build's defaults, and its probes read the build's
    /// files (`qwen/qwen3/hybrid`). Needed when the contract's builds are of
    /// several classes; the error lists them.
    #[arg(long)]
    pub class: Option<String>,

    /// A tag's value, as `name=value`; repeatable.
    ///
    /// The value reads as JSON when it can (`instruct=true`,
    /// `language=["en"]`), else as a string. It replaces the class's and the
    /// computed ones (`language`, `parameters`).
    #[arg(long = "tag", value_name = "NAME=VALUE")]
    pub tags: Vec<String>,

    /// The build's full name, `publisher/build`.
    ///
    /// The repo's, lowercased, when omitted: `hf:Acme/Qwen3-Tiny` is
    /// `acme/qwen3-tiny`.
    #[arg(long)]
    pub name: Option<String>,

    /// The build's description.
    #[arg(long)]
    pub description: Option<String>,

    /// The family group the build joins, by its full name.
    ///
    /// Needed when the contract's builds are in several families.
    #[arg(long)]
    pub join: Option<String>,

    /// Where to write the extension; stdout when omitted.
    #[arg(short = 'o', long = "out", value_name = "FILE")]
    pub out: Option<PathBuf>,
}

impl ProbeArgs {
    /// Probes the repo into a catalog extension and writes it, the build of
    /// the contract `contract_for` reads from the repo.
    ///
    /// The probe reads the process catalog (the built-in one, and any
    /// `--catalog-ext-path` / `--catalog-ext-yaml`). An extension that
    /// doesn't import over it is printed to stderr, and the problems are the
    /// error.
    ///
    /// # Errors
    /// As [`HubProbe::open`], `contract_for`, [`HubProbe::expand`] and
    /// [`HubProbe::check`]; a write that fails.
    pub fn run(
        &self,
        command: &str,
        contract_for: impl FnOnce(&HubProbe<'_>) -> BunsenResult<String>,
    ) -> BunsenResult<()> {
        self.logging
            .init(LogPolicy::new(LevelFilter::Info, LevelFilter::Warn))?;
        let repo = self.repo.strip_prefix("hf:").ok_or_else(|| {
            BunsenError::policy(format!("`{}`: a repo is `hf:org/repo`", self.repo))
        })?;
        let stack = process_stack()?;
        let probe = HubProbe::open(&HttpRemote, &stack, repo, &self.revision)?;
        log::info!("{repo} at {}", probe.repo().revision);
        let request = HubProbeRequest {
            contract: contract_for(&probe)?,
            class: self.class.clone(),
            join: self.join.clone(),
            name: self.name.clone(),
            description: self.description.clone(),
            tags: self
                .tags
                .iter()
                .map(|t| tag(t))
                .collect::<BunsenResult<_>>()?,
        };
        let layer = probe.expand(&request)?;
        let text = format!(
            "# `bunsen-tool {command} {}` at {}: load it with `--catalog-ext-path`.\n{}",
            self.repo,
            probe.repo().revision,
            BunsenCatalog::from_node(layer.clone())?
                .to_node()
                .to_yaml()?
        );
        if let Err(e) = probe.check(&layer) {
            eprintln!("{text}");
            return Err(e);
        }
        match &self.out {
            Some(path) => std::fs::write(path, text).map_err(sys_at("write", path)),
            None => {
                print!("{text}");
                Ok(())
            }
        }
    }
}

/// A `--tag name=value`: the value as JSON when it reads as JSON, else as a
/// string.
fn tag(flag: &str) -> BunsenResult<(String, serde_json::Value)> {
    let (name, value) = flag
        .split_once('=')
        .ok_or_else(|| BunsenError::policy(format!("`--tag {flag}`: a tag is `name=value`")))?;
    let value = serde_json::from_str(value)
        .unwrap_or_else(|_| serde_json::Value::String(value.to_string()));
    Ok((name.to_string(), value))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tag's value reads as JSON when it can, else as a string; a flag
    /// with no `=` is refused.
    #[test]
    fn test_tags() {
        assert_eq!(
            tag("instruct=true").unwrap(),
            ("instruct".into(), serde_json::json!(true))
        );
        assert_eq!(
            tag(r#"language=["en","*"]"#).unwrap(),
            ("language".into(), serde_json::json!(["en", "*"]))
        );
        assert_eq!(
            tag("license=MIT").unwrap(),
            ("license".into(), serde_json::json!("MIT"))
        );
        assert!(tag("instruct").is_err());
    }
}
