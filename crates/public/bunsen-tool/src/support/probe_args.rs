//! [`ProbeArgs`]: the flags of every area's `probe`, and the run they share.

use std::path::PathBuf;

use bunsen::{
    data::catalog::{
        BunsenCatalog,
        document::OrderedNode,
        process_catalog,
    },
    errors::{
        BunsenBlame,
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
use bunsen_app::{
    cache::WeightsCacheArgs,
    logging::{
        LevelFilter,
        LogArgs,
        LogPolicy,
    },
};

/// What an area's probe reads from the repo: the contract its build is of,
/// and what the area knows of it beyond the flags.
#[derive(Clone, Debug, Default)]
pub struct ProbeTarget {
    /// The contract, by its name in `$contracts` (`qwen3-lm`).
    pub contract: String,

    /// The build's template class, when the repo picks one (a timm repo's
    /// architecture's); `--class` overrides it.
    pub class: Option<String>,

    /// Slots bound to catalog resources, `(slot, /name)`: a timm head's
    /// `ImageNet` label set, say.
    pub refs: Vec<(String, String)>,
}

impl From<String> for ProbeTarget {
    fn from(contract: String) -> Self {
        Self {
            contract,
            ..Self::default()
        }
    }
}

/// A probe's flags: the repo, and what the build needs that the repo's files
/// don't say.
#[derive(clap::Args, Debug)]
pub struct ProbeArgs {
    /// The log levels.
    #[clap(flatten)]
    pub logging: LogArgs,

    /// The weights cache a scan of the repo's checkpoint fetches it into.
    #[clap(flatten)]
    pub cache: WeightsCacheArgs,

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

    /// A slot's file, as `slot=path`; repeatable.
    ///
    /// For a repo whose file names the slot's formats don't pick out: the
    /// file must be one of the formats takes.
    #[arg(long = "file", value_name = "SLOT=PATH")]
    pub files: Vec<String>,

    /// A contract argument, as `name=value` or `name=@file`; repeatable.
    ///
    /// The value reads as JSON when it can, else as a string; `@file` reads a
    /// YAML (or JSON) file: `--arg geometry=@geometry.yml`.
    #[arg(long = "arg", value_name = "NAME=VALUE")]
    pub args: Vec<String>,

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
    /// the target `target_for` reads from the repo.
    ///
    /// The probe reads the process catalog (the built-in one, and any
    /// `--catalog-ext-path` / `--catalog-ext-yaml`). An extension that
    /// doesn't import over it is printed to stderr, and the problems are the
    /// error.
    ///
    /// # Errors
    /// As [`HubProbe::open`], `target_for`, [`HubProbe::expand`] and
    /// [`HubProbe::check`]; a write that fails.
    pub fn run(
        &self,
        command: &str,
        target_for: impl FnOnce(&HubProbe<'_>) -> BunsenResult<ProbeTarget>,
    ) -> BunsenResult<()> {
        self.run_scanning(command, target_for, |_, _, _| Ok(Vec::new()))
    }

    /// [`run`](Self::run), with `scan` between the expansion and the check:
    /// given the probe, the expanded layer and the contract, the arguments
    /// it reads from the repo's files (a geometry from the checkpoint, say).
    /// One the command line states is not replaced; any other is added, and
    /// the layer expanded again.
    ///
    /// # Errors
    /// As [`run`](Self::run), and `scan`.
    pub fn run_scanning(
        &self,
        command: &str,
        target_for: impl FnOnce(&HubProbe<'_>) -> BunsenResult<ProbeTarget>,
        scan: impl FnOnce(
            &HubProbe<'_>,
            &OrderedNode,
            &str,
        ) -> BunsenResult<Vec<(String, serde_json::Value)>>,
    ) -> BunsenResult<()> {
        self.logging
            .try_init(LogPolicy::new(LevelFilter::Info, LevelFilter::Warn))?;
        let repo = self.repo.strip_prefix("hf:").ok_or_else(|| {
            BunsenError::constraint(format!("`{}`: a repo is `hf:org/repo`", self.repo))
                .with_blame(BunsenBlame::User)
        })?;
        let stack = process_catalog()?;
        let probe = HubProbe::open(&HttpRemote, &stack, repo, &self.revision)?;
        log::info!("{repo} at {}", probe.repo().revision);
        let target = target_for(&probe)?;
        let mut request = HubProbeRequest {
            contract: target.contract,
            class: self.class.clone().or(target.class),
            refs: target.refs,
            join: self.join.clone(),
            name: self.name.clone(),
            description: self.description.clone(),
            tags: self
                .tags
                .iter()
                .map(|t| tag(t))
                .collect::<BunsenResult<_>>()?,
            files: self
                .files
                .iter()
                .map(|f| {
                    f.split_once('=')
                        .map(|(slot, path)| (slot.to_string(), path.to_string()))
                        .ok_or_else(|| {
                            BunsenError::constraint(format!("`--file {f}`: a file is `slot=path`"))
                                .with_blame(BunsenBlame::User)
                        })
                })
                .collect::<BunsenResult<_>>()?,
            args: self
                .args
                .iter()
                .map(|a| arg(a))
                .collect::<BunsenResult<_>>()?,
        };
        let mut layer = probe.expand(&request)?;
        let scanned: Vec<_> = scan(&probe, &layer, &request.contract)?
            .into_iter()
            .filter(|(name, _)| !request.args.iter().any(|(n, _)| n == name))
            .collect();
        if !scanned.is_empty() {
            request.args.extend(scanned);
            layer = probe.expand(&request)?;
        }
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
    let (name, value) = flag.split_once('=').ok_or_else(|| {
        BunsenError::constraint(format!("`--tag {flag}`: a tag is `name=value`"))
            .with_blame(BunsenBlame::User)
    })?;
    let value = serde_json::from_str(value)
        .unwrap_or_else(|_| serde_json::Value::String(value.to_string()));
    Ok((name.to_string(), value))
}

/// A `--arg name=value`: the value as JSON when it reads as JSON, else as a
/// string; `name=@file`, the YAML (or JSON) file's document.
fn arg(flag: &str) -> BunsenResult<(String, serde_json::Value)> {
    let (name, value) = flag.split_once('=').ok_or_else(|| {
        BunsenError::constraint(format!("`--arg {flag}`: an argument is `name=value`"))
            .with_blame(BunsenBlame::User)
    })?;
    let value = match value.strip_prefix('@') {
        Some(path) => {
            let text = std::fs::read_to_string(path).map_err(sys_at("read", path))?;
            bunsen::data::catalog::document::OrderedNode::from_yaml(&text)
                .map_err(|e| e.context(format!("`--arg {name}=@{path}`")))?
                .into_value()
        }
        None => serde_json::from_str(value)
            .unwrap_or_else(|_| serde_json::Value::String(value.to_string())),
    };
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
            tag(r#"language=["en","de"]"#).unwrap(),
            ("language".into(), serde_json::json!(["en", "de"]))
        );
        assert_eq!(
            tag("license=MIT").unwrap(),
            ("license".into(), serde_json::json!("MIT"))
        );
        assert!(tag("instruct").is_err());
    }

    /// An argument reads as JSON, a string, or a YAML file's document.
    #[test]
    fn test_args() {
        assert_eq!(
            arg(r#"geometry={"layers":4}"#).unwrap(),
            ("geometry".into(), serde_json::json!({"layers": 4}))
        );
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("g.yml");
        std::fs::write(&path, "layers: 4\nwidth: 384\n").unwrap();
        assert_eq!(
            arg(&format!("geometry=@{}", path.display())).unwrap(),
            (
                "geometry".into(),
                serde_json::json!({"layers": 4, "width": 384})
            )
        );
        assert!(arg("geometry").is_err());
    }
}
