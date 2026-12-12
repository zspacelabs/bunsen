//! [`HubProbe`]: a Hub repo's build, written as a source and built.

use alloc::collections::{
    BTreeMap,
    BTreeSet,
};

use serde::Deserialize;
use serde_json::Value;

use super::{
    CatalogLayerBuilder,
    CatalogRemote,
    hub_listing,
};
use crate::{
    data::{
        catalog::{
            BunsenCatalog,
            BunsenCatalogStack,
            CatalogName,
            CatalogRef,
            document::OrderedNode,
        },
        resources::hub::{
            HUB_ORIGIN,
            HubEntry,
            HubRepo,
        },
    },
    errors::{
        BunsenError,
        BunsenResult,
    },
};

/// The label a probed layer is imported under, and names its problems by.
pub const PROBED_LAYER: &str = "probed";

/// What the Hub says of a repo at a revision: the commit, and the card's
/// license.
#[derive(Debug, Deserialize)]
struct RepoInfo {
    sha: String,
    #[serde(default, rename = "cardData")]
    card_data: Option<CardData>,
}

#[derive(Debug, Deserialize)]
struct CardData {
    license: Option<String>,
}

/// What a probe asks of the build it writes, beyond what the repo says.
#[derive(Clone, Debug, Default)]
pub struct HubProbeRequest {
    /// The contract the build is of, by its name in `$contracts`
    /// (`qwen3-lm`).
    pub contract: String,

    /// Its template class, by its full name (`qwen/qwen3/hybrid`); when
    /// `None`, the one class the contract's builds share, if they share one.
    pub class: Option<String>,

    /// The group it joins for the family facet (`qwen/qwen3`); when `None`,
    /// the one family the contract's builds are in, if they share one.
    pub join: Option<String>,

    /// Its full name, `publisher/build`; when `None`, the repo's, lowercased.
    pub name: Option<String>,

    /// Its description; when `None`, "`org/repo`, probed."
    pub description: Option<String>,

    /// Tag values, over the class's and the computed ones (`language`,
    /// `parameters`), in order.
    pub tags: Vec<(String, Value)>,
}

/// A Hub repo, at the commit its revision resolves to, as a probe reads it:
/// its files and its card's license.
pub struct HubProbe<'a> {
    remote: &'a dyn CatalogRemote,
    stack: &'a BunsenCatalogStack,
    origin: String,
    repo: HubRepo,
    license: Option<String>,
    listing: BTreeMap<String, HubEntry>,
}

impl<'a> HubProbe<'a> {
    /// `repo` (`org/name`) at `revision` (a branch, tag or commit), read
    /// through `remote` from the first of `stack`'s Hub mirrors: the commit
    /// it resolves to, its card's license, and its files.
    ///
    /// # Errors
    /// What the remote answers instead;
    /// [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource)
    /// when the Hub's answer doesn't read.
    pub fn open(
        remote: &'a dyn CatalogRemote,
        stack: &'a BunsenCatalogStack,
        repo: &str,
        revision: &str,
    ) -> BunsenResult<Self> {
        let origin = stack
            .hub_origins()
            .into_iter()
            .next()
            .unwrap_or_else(|| HUB_ORIGIN.to_string());
        let at = HubRepo::new(repo, revision);
        let url = at.info_url_at(&origin);
        let info: RepoInfo = serde_json::from_slice(&remote.get(&url)?).map_err(|e| {
            BunsenError::invalid_resource(format!("{url}: not a repo's information: {e}"))
        })?;
        let repo = HubRepo::new(repo, info.sha);
        let listing = hub_listing(remote, &repo, &origin)?;
        Ok(Self {
            remote,
            stack,
            origin,
            license: info.card_data.and_then(|c| c.license),
            repo,
            listing,
        })
    }

    /// The repo, at its commit.
    pub fn repo(&self) -> &HubRepo {
        &self.repo
    }

    /// Whether the repo holds `path`.
    pub fn has(
        &self,
        path: &str,
    ) -> bool {
        self.listing.contains_key(path)
    }

    /// The bytes of `path`, from the repo.
    ///
    /// # Errors
    /// [`Lookup`](crate::errors::BunsenErrorKind::Lookup) when the repo
    /// doesn't hold it; what the remote answers instead.
    pub fn file(
        &self,
        path: &str,
    ) -> BunsenResult<Vec<u8>> {
        if !self.has(path) {
            return Err(BunsenError::lookup(crate::errors::LookupError::missing(
                format!("{}'s files at {}", self.repo.repo, self.repo.revision),
                path,
            )));
        }
        self.remote.get(&self.repo.file_url_at(&self.origin, path))
    }

    /// The layer that declares the repo's build, as `request` asks:
    /// [`expand`](Self::expand)ed, then [`check`](Self::check)ed.
    ///
    /// # Errors
    /// As [`expand`](Self::expand) and [`check`](Self::check).
    pub fn build(
        &self,
        request: &HubProbeRequest,
    ) -> BunsenResult<OrderedNode> {
        let layer = self.expand(request)?;
        self.check(&layer)?;
        Ok(layer)
    }

    /// The layer that declares the repo's build, as `request` asks: its
    /// source written from the repo and the stack, built as the built-in
    /// catalog's layers are (each file pinned, its class's probes run).
    ///
    /// # Errors
    /// - [`Policy`](crate::errors::BunsenErrorKind::Policy): a name that isn't
    ///   `publisher/build`, a class or family `request` must name, or a slot
    ///   the repo has no file for.
    /// - What the remote answers instead, or the build of the layer finds.
    pub fn expand(
        &self,
        request: &HubProbeRequest,
    ) -> BunsenResult<OrderedNode> {
        let source = self.source(request)?;
        CatalogLayerBuilder::new(self.remote, false)
            .with_base(self.stack)
            .with_origins(self.stack.hub_origins())
            .build(source, None)
    }

    /// Checks `layer` by importing it over the stack, as
    /// [`PROBED_LAYER`].
    ///
    /// # Errors
    /// Each problem the import finds: a tag the family requires and nothing
    /// set, say; under a frame naming the flags that set what is missing.
    pub fn check(
        &self,
        layer: &OrderedNode,
    ) -> BunsenResult<()> {
        let mut stack = self.stack.clone();
        stack
            .push(PROBED_LAYER, None, BunsenCatalog::from_node(layer.clone())?)
            .map_err(|e| {
                e.context(
                    "the probed build doesn't import over the catalog (`--tag name=value` sets a \
                     tag, `--class` its template class, `--name` its name)",
                )
            })
    }

    /// The source layer of the repo's build.
    fn source(
        &self,
        request: &HubProbeRequest,
    ) -> BunsenResult<OrderedNode> {
        let contract = self
            .stack
            .expect_contract(&CatalogRef::parse(&request.contract)?)?
            .name()
            .clone();
        let kin = self.kin(&contract)?;
        let class = match &request.class {
            Some(class) => Some(class.clone()),
            None => one(&kin.classes, "template class", "--class")?,
        };
        let join = match &request.join {
            Some(join) => Some(join.clone()),
            None => one(&kin.families, "family", "--join")?,
        };

        let (org, repo_name) =
            self.repo.repo.split_once('/').ok_or_else(|| {
                BunsenError::policy(format!("`{}` is not org/repo", self.repo.repo))
            })?;
        let name = request
            .name
            .clone()
            .unwrap_or_else(|| format!("{org}/{repo_name}").to_lowercase());
        let (publisher, build_name) = match name.split('/').collect::<Vec<_>>().as_slice() {
            [publisher, build] => (publisher.to_string(), build.to_string()),
            _ => {
                return Err(BunsenError::policy(format!(
                    "the build's name `{name}` is not `publisher/build`"
                )));
            }
        };
        CatalogName::parse(&name)
            .map_err(|e| e.as_policy().context("the build's name (`--name` sets it)"))?;

        let mut resources = Vec::new();
        let mut slots = Vec::new();
        let lineage = self.stack.contract_lineage(&contract);
        for (slot, spec) in lineage.iter().flat_map(|(_, c)| c.resources.iter()) {
            match self.slot_resource(slot, &spec.formats)? {
                Some(resource) => {
                    slots.push((slot.clone(), str_node(slot)));
                    resources.push((slot.clone(), resource));
                }
                None if spec.optional => {}
                None => {
                    return Err(BunsenError::policy(format!(
                        "{}: no file for the slot `{slot}` of `{}` (it takes {})",
                        self.repo.repo,
                        request.contract,
                        spec.formats
                            .iter()
                            .map(|f| format!("`{f}`"))
                            .collect::<Vec<_>>()
                            .join(" or ")
                    )));
                }
            }
        }

        let mut tags: Vec<(String, Value)> = vec![("language".into(), serde_json::json!(["*"]))];
        if let Some(parameters) = self.parameters()? {
            tags.push(("parameters".into(), Value::from(parameters)));
        }
        for (tag, value) in &request.tags {
            tags.retain(|(t, _)| t != tag);
            tags.push((tag.clone(), value.clone()));
        }

        let mut build = vec![
            ("$kind".to_string(), str_node("build")),
            (
                "$description".into(),
                str_node(
                    &request
                        .description
                        .clone()
                        .unwrap_or_else(|| format!("`{}`, probed.", self.repo.repo)),
                ),
            ),
        ];
        if let Some(license) = &self.license {
            build.push(("$license".into(), str_node(license)));
        }
        build.push((
            "$origin".into(),
            str_node(&format!("{HUB_ORIGIN}/{}", self.repo.repo)),
        ));
        if let Some(class) = &class {
            build.push(("$template_class".into(), str_node(&format!("/{class}"))));
        }
        build.push(("$contract".into(), str_node(&request.contract)));
        if let Some(join) = &join {
            build.push((
                "$join".into(),
                OrderedNode::Seq(vec![str_node(&format!("/{join}"))]),
            ));
        }
        for (tag, value) in tags {
            build.push((tag, OrderedNode::Scalar(value)));
        }
        build.push((
            "$hub".into(),
            OrderedNode::Map(vec![
                ("$repo".into(), str_node(&self.repo.repo)),
                ("$revision".into(), str_node(&self.repo.revision)),
            ]),
        ));
        build.push(("$resources".into(), OrderedNode::Map(slots)));
        build.extend(resources);

        let mut namespace = vec![("$kind".to_string(), str_node("namespace"))];
        let declared = CatalogName::parse(&publisher)
            .ok()
            .and_then(|p| self.stack.declaration(&p))
            .is_some();
        if declared {
            namespace.push(("$merge".into(), str_node("update")));
        } else {
            namespace.push(("$facet".into(), str_node("publisher")));
            namespace.push((
                "$description".into(),
                str_node(&format!("{org}, on the Hugging Face Hub.")),
            ));
        }
        namespace.push((build_name, OrderedNode::Map(build)));
        Ok(OrderedNode::Map(vec![
            (
                "$description".into(),
                str_node(&format!("`{}`, probed.", self.repo.repo)),
            ),
            (publisher, OrderedNode::Map(namespace)),
        ]))
    }

    /// The classes and families of the contract's builds.
    fn kin(
        &self,
        contract: &CatalogName,
    ) -> BunsenResult<Kin> {
        let family = CatalogName::parse("family")?;
        let mut kin = Kin::default();
        for build in self.stack.builds_of_contract(contract) {
            let build = self.stack.resolve_build(&build)?;
            if let Some(class) = build.template_chain.last()
                && class.leaf() != crate::data::catalog::document::TEMPLATE_CLASS_ROOT
            {
                kin.classes.insert(class.to_string());
            }
            if let Some(group) = build.facets.get(&family) {
                kin.families.insert(group.to_string());
            }
        }
        Ok(kin)
    }

    /// The resource for `slot`, from the repo's files: one of `formats`'
    /// files, the first the repo holds; `None` when it holds none.
    fn slot_resource(
        &self,
        slot: &str,
        formats: &[String],
    ) -> BunsenResult<Option<OrderedNode>> {
        for format in formats {
            match format.as_str() {
                "safetensors" if self.has(SAFETENSORS) => {
                    return Ok(Some(resource_node(SAFETENSORS, format, None)));
                }
                "safetensors-index" if self.has(SAFETENSORS_INDEX) => {
                    let shards = self.shards()?;
                    return Ok(Some(resource_node(SAFETENSORS_INDEX, format, Some(shards))));
                }
                "safetensors" | "safetensors-index" => {}
                other => {
                    let file = if other == "json" {
                        format!("{slot}.json")
                    } else if other.contains('.') {
                        other.to_string()
                    } else {
                        continue;
                    };
                    if self.has(&file) {
                        return Ok(Some(resource_node(&file, format, None)));
                    }
                }
            }
        }
        Ok(None)
    }

    /// The shards a safetensors index names, in order.
    fn shards(&self) -> BunsenResult<Vec<String>> {
        #[derive(Deserialize)]
        struct Index {
            weight_map: BTreeMap<String, String>,
        }
        let bytes = self.file(SAFETENSORS_INDEX)?;
        let index: Index = serde_json::from_slice(&bytes).map_err(|e| {
            BunsenError::invalid_resource(format!("{SAFETENSORS_INDEX}: not an index: {e}"))
        })?;
        let shards: BTreeSet<String> = index.weight_map.into_values().collect();
        Ok(shards.into_iter().collect())
    }

    /// The parameters of the repo's safetensors checkpoint, from its
    /// headers' shapes; `None` when it has none.
    fn parameters(&self) -> BunsenResult<Option<u64>> {
        let files = if self.has(SAFETENSORS) {
            vec![SAFETENSORS.to_string()]
        } else if self.has(SAFETENSORS_INDEX) {
            self.shards()?
        } else {
            return Ok(None);
        };
        let mut total = 0u64;
        for file in files {
            let url = self.repo.file_url_at(&self.origin, &file);
            let head = self.remote.get_prefix(&url, 8)?;
            let len =
                u64::from_le_bytes(head.get(..8).and_then(|b| b.try_into().ok()).ok_or_else(
                    || BunsenError::invalid_resource(format!("{file}: not a safetensors file")),
                )?);
            let bytes = self.remote.get_prefix(&url, 8 + len)?;
            total += safetensors_parameters(&bytes[8..]).map_err(|e| e.context(file))?;
        }
        Ok(Some(total))
    }
}

/// A single-file safetensors checkpoint.
const SAFETENSORS: &str = "model.safetensors";

/// A sharded safetensors checkpoint's index.
const SAFETENSORS_INDEX: &str = "model.safetensors.index.json";

/// The template classes and families a contract's builds are of.
#[derive(Default)]
struct Kin {
    classes: BTreeSet<String>,
    families: BTreeSet<String>,
}

/// The one of `names`, when there is one; else `flag` must name one.
fn one(
    names: &BTreeSet<String>,
    what: &str,
    flag: &str,
) -> BunsenResult<Option<String>> {
    match names.len() {
        0 => Ok(None),
        1 => Ok(names.first().cloned()),
        _ => Err(BunsenError::policy(format!(
            "the contract's builds are of several: name its {what} with `{flag}` ({})",
            names.iter().cloned().collect::<Vec<_>>().join(", ")
        ))),
    }
}

/// The element count of the tensors a safetensors header lists.
fn safetensors_parameters(header: &[u8]) -> BunsenResult<u64> {
    let header: BTreeMap<String, Value> = serde_json::from_slice(header).map_err(|e| {
        BunsenError::invalid_resource(format!("a safetensors header that doesn't read: {e}"))
    })?;
    Ok(header
        .iter()
        .filter(|(name, _)| name.as_str() != "__metadata__")
        .filter_map(|(_, t)| t.get("shape").and_then(Value::as_array))
        .map(|shape| shape.iter().filter_map(Value::as_u64).product::<u64>())
        .sum())
}

fn str_node(text: &str) -> OrderedNode {
    OrderedNode::Scalar(Value::String(text.to_string()))
}

/// A resource entry for `file` in `format`, with its shards.
fn resource_node(
    file: &str,
    format: &str,
    shards: Option<Vec<String>>,
) -> OrderedNode {
    let mut node = vec![
        ("$kind".to_string(), str_node("resource")),
        ("$file".into(), str_node(file)),
        ("$format".into(), str_node(format)),
    ];
    if let Some(shards) = shards {
        node.push((
            "$shards".into(),
            OrderedNode::Seq(
                shards
                    .iter()
                    .map(|s| OrderedNode::Map(vec![("$file".into(), str_node(s))]))
                    .collect(),
            ),
        ));
    }
    OrderedNode::Map(node)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        data::catalog::builtin_stack,
        kits::support::pretrained::catalog_build::testing::FakeRemote,
    };

    const COMMIT: &str = "1234567890123456789012345678901234567890";

    /// A safetensors file of two tensors, 2x3 and 4: 10 parameters.
    fn checkpoint() -> Vec<u8> {
        let header = br#"{"a":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},"b":{"dtype":"F32","shape":[4],"data_offsets":[24,40]},"__metadata__":{"format":"pt"}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[0u8; 40]);
        bytes
    }

    /// A Qwen3 repo on a fake Hub, at `COMMIT`.
    fn remote() -> FakeRemote {
        let repo = HubRepo::new("Acme/Qwen3-Tiny", COMMIT);
        let weights: &'static [u8] = Box::leak(checkpoint().into_boxed_slice());
        let mut remote = FakeRemote::default().with_repo(
            &repo,
            &[
                ("config.json", br#"{"torch_dtype": "bfloat16"}"#),
                ("tokenizer.json", b"{}"),
                (
                    "tokenizer_config.json",
                    br#"{"chat_template": "{{ messages }}"}"#,
                ),
                (
                    "generation_config.json",
                    br#"{"eos_token_id": [7], "temperature": 0.6}"#,
                ),
            ],
            &[("model.safetensors", weights)],
        );
        remote.bodies.insert(
            HubRepo::new("Acme/Qwen3-Tiny", "main").info_url_at(HUB_ORIGIN),
            format!(r#"{{"sha": "{COMMIT}", "cardData": {{"license": "apache-2.0"}}}}"#)
                .into_bytes(),
        );
        remote
    }

    fn request() -> HubProbeRequest {
        HubProbeRequest {
            contract: "qwen3-lm".into(),
            class: Some("qwen/qwen3/hybrid".into()),
            ..HubProbeRequest::default()
        }
    }

    /// A repo's build: named for the repo under a publisher for its org,
    /// joined to the contract's family, pinned at the commit `main` is, its
    /// license the card's, its parameters its headers', its files its
    /// contract's slots', and its class's probes run; it imports over the
    /// stack.
    #[test]
    fn test_a_repo_probes_into_a_build() {
        let stack = builtin_stack().unwrap();
        let remote = remote();
        let probe = HubProbe::open(&remote, &stack, "Acme/Qwen3-Tiny", "main").unwrap();
        assert_eq!(probe.repo().revision, COMMIT);
        let layer = probe.build(&request()).unwrap();

        let mut extended = stack.clone();
        extended
            .push(PROBED_LAYER, None, BunsenCatalog::from_node(layer).unwrap())
            .unwrap();
        let build = extended
            .resolve_build(&CatalogName::parse("acme/qwen3-tiny").unwrap())
            .unwrap();
        assert_eq!(build.license.as_deref(), Some("apache-2.0"));
        assert_eq!(
            build.origin.as_deref(),
            Some("https://huggingface.co/Acme/Qwen3-Tiny")
        );
        assert_eq!(build.tag("parameters"), Some(&serde_json::json!(10)));
        assert_eq!(build.tag("language"), Some(&serde_json::json!(["*"])));
        assert_eq!(build.tag("family"), Some(&serde_json::json!("qwen/qwen3")));
        assert_eq!(build.tag("publisher"), Some(&serde_json::json!("acme")));
        assert_eq!(
            build.resources.keys().collect::<Vec<_>>(),
            [
                "checkpoint",
                "config",
                "generation_config",
                "tokenizer",
                "tokenizer_config"
            ]
        );
        // The class's probes ran: the chat template and the stop ids.
        assert_eq!(
            build.presets.common["generation"]["stop_ids"],
            serde_json::json!([7])
        );
        assert_eq!(
            build.presets.common["generation"]["chat_template"],
            serde_json::json!({"file": "tokenizer_config"})
        );
    }

    /// A contract whose builds are of several classes needs one named; a
    /// tag the family requires that nothing sets fails the import, naming
    /// it; a name that isn't `publisher/build` is refused.
    #[test]
    fn test_refusals() {
        let stack = builtin_stack().unwrap();
        let remote = remote();
        let probe = HubProbe::open(&remote, &stack, "Acme/Qwen3-Tiny", "main").unwrap();

        let err = probe
            .build(&HubProbeRequest {
                class: None,
                ..request()
            })
            .unwrap_err();
        assert!(err.to_string().contains("`--class`"), "{err}");

        let err = probe
            .build(&HubProbeRequest {
                class: Some("qwen/qwen3/common".into()),
                ..request()
            })
            .unwrap_err();
        let report = format!("{err:#}");
        assert!(report.contains("instruct"), "{report}");

        let err = probe
            .build(&HubProbeRequest {
                name: Some("acme".into()),
                ..request()
            })
            .unwrap_err();
        assert!(err.to_string().contains("`publisher/build`"), "{err}");
    }
}
