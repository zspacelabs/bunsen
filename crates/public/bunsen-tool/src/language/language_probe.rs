//! `language probe`.

use bunsen::{
    errors::{
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
    },
    kits::language::generation::pretrained::{
        lm_kit_factories,
        lm_kit_for_architectures,
    },
};

use crate::support::{
    ProbeArgs,
    ProbeTarget,
};

/// Writes a catalog extension for a Hub repo's language model, to load with
/// `--catalog-ext-path`.
///
/// The repo's `config.json` `architectures` pick the kit's loader for that
/// upstream layout, and so the contract. Its build is named for the repo
/// under a publisher for its org, joins the family its contract's builds are
/// in, is pinned at the commit the revision is, takes
/// its license from the repo's card and its parameters from its safetensors
/// headers, binds its files to its contract's slots, and runs its template
/// class's probes over them. The extension is checked over the catalog
/// before it is written.
#[derive(clap::Args, Debug)]
pub struct LanguageProbeCommand {
    #[clap(flatten)]
    pub args: ProbeArgs,
}

impl LanguageProbeCommand {
    pub fn run(&self) -> BunsenResult<()> {
        self.args.run("language probe", |probe| {
            let config: serde_json::Value = serde_json::from_slice(&probe.file("config.json")?)
                .or_category(BunsenErrorCategory::Malformed, "config.json")?;
            let architectures: Vec<String> = config["architectures"]
                .as_array()
                .map(|names| {
                    names
                        .iter()
                        .filter_map(|n| n.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            let kits = lm_kit_factories()?;
            let kit = lm_kit_for_architectures(&kits, &architectures).ok_or_else(|| {
                BunsenError::unsupported(format!(
                    "its config.json names {architectures:?}, which no language kit builds"
                ))
            })?;
            kit.rows()?
                .into_iter()
                .find_map(|(_, row)| row.contract.as_ref().and_then(|c| c.contract_path()))
                .map(ProbeTarget::from)
                .ok_or_else(|| {
                    BunsenError::unsupported(format!(
                        "the kit `{}` has no catalog builds",
                        kit.kit()
                    ))
                })
        })
    }
}
