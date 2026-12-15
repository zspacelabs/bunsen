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
    catalog_layer_builder::canonical_language,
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
        BunsenBlame,
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
        LookupError,
    },
};

/// The label a probed layer is imported under, and names its problems by.
pub const PROBED_LAYER: &str = "probed";

/// What the Hub says of a repo at a revision: the commit, and the card's
/// license and languages.
#[derive(Debug, Deserialize)]
struct RepoInfo {
    sha: String,
    #[serde(default, rename = "cardData")]
    card_data: Option<CardData>,
}

#[derive(Debug, Deserialize)]
struct CardData {
    license: Option<String>,
    /// One language or a list, as a card's metadata writes it.
    #[serde(default)]
    language: Option<Value>,
}

impl CardData {
    /// The languages the card lists, in its order, as canonical BCP 47 tags
    /// (its `tl` is `fil`); those that aren't tags (`multilingual`, say) are
    /// logged and left out.
    fn languages(&self) -> Vec<String> {
        let listed: Vec<&str> = match &self.language {
            Some(Value::String(one)) => vec![one.as_str()],
            Some(Value::Array(many)) => many.iter().filter_map(Value::as_str).collect(),
            _ => Vec::new(),
        };
        let mut languages: Vec<String> = Vec::new();
        for listed in listed {
            match canonical_language(listed) {
                Ok(tag) if !languages.contains(&tag) => languages.push(tag),
                Ok(_) => {}
                Err(e) => log::warn!("the card's language: {e}; left out"),
            }
        }
        languages
    }
}

/// What a probe asks of the build it writes, beyond what the repo says.
#[derive(Clone, Debug, Default)]
pub struct HubProbeRequest {
    /// The contract the build is of, by its name in `$contracts`
    /// (`qwen3-lm`).
    pub contract: String,

    /// Its template class, by its full name (`qwen/qwen3/hybrid`); when
    /// `None`, the one class the contract's builds share, if they share one.
    /// The build doesn't restate a contract or a join the class states.
    pub class: Option<String>,

    /// The group it joins for the family facet (`qwen/qwen3`); when `None`,
    /// the class's, else the one family the contract's builds are in, if
    /// they share one.
    pub join: Option<String>,

    /// Its full name, `publisher/build`; when `None`, the repo's, lowercased.
    pub name: Option<String>,

    /// Its description; when `None`, "`org/repo`, probed."
    pub description: Option<String>,

    /// Tag values, over the class's and the computed ones (`language`, the
    /// card's, and `parameters`), in order.
    pub tags: Vec<(String, Value)>,

    /// Slots bound to the repo's files by hand, `(slot, path)`, over the
    /// files the slots' formats would pick.
    pub files: Vec<(String, String)>,

    /// Slots bound to catalog resources, `(slot, /name)`, in place of the
    /// repo's files: a shared label set (`/imagenet/synsets-1k`), say.
    pub refs: Vec<(String, String)>,

    /// The contract's argument slots, bound: `$args` (`geometry`, say).
    pub args: Vec<(String, Value)>,
}

/// A Hub repo, at the commit its revision resolves to, as a probe reads it:
/// its files, and its card's license and languages.
pub struct HubProbe<'a> {
    remote: &'a dyn CatalogRemote,
    stack: &'a BunsenCatalogStack,
    origin: String,
    repo: HubRepo,
    license: Option<String>,
    languages: Vec<String>,
    listing: BTreeMap<String, HubEntry>,
}

impl<'a> HubProbe<'a> {
    /// `repo` (`org/name`) at `revision` (a branch, tag or commit), read
    /// through `remote` from the first of `stack`'s Hub mirrors: the commit
    /// it resolves to, its card's license and languages, and its files.
    ///
    /// # Errors
    /// What the remote answers instead;
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed)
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
        let info: RepoInfo = serde_json::from_slice(&remote.get(&url)?)
            .or_category_with(BunsenErrorCategory::Malformed, || {
                format!("{url}: not a repo's information")
            })?;
        let repo = HubRepo::new(repo, info.sha);
        let listing = hub_listing(remote, &repo, &origin)?;
        Ok(Self {
            remote,
            stack,
            origin,
            languages: info
                .card_data
                .as_ref()
                .map(CardData::languages)
                .unwrap_or_default(),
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
    /// [`Absent`](crate::errors::BunsenErrorCategory::Absent) when the repo
    /// doesn't hold it; what the remote answers instead.
    pub fn file(
        &self,
        path: &str,
    ) -> BunsenResult<Vec<u8>> {
        if !self.has(path) {
            return Err(BunsenError::absent(LookupError::missing(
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
    /// - [`Constraint`](crate::errors::BunsenErrorCategory::Constraint)/
    ///   [`User`](crate::errors::BunsenBlame::User): a name that isn't
    ///   `publisher/build`, a class or family `request` must name, or a slot
    ///   the repo has no file for.
    /// - [`Absent`](crate::errors::BunsenErrorCategory::Absent), with a
    ///   [`LookupError`] naming what there is: a slot `request` names that the
    ///   contract has not, or a file it names that the repo has not.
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

    /// The files `slot` binds in `layer`, a probe's (as
    /// [`expand`](Self::expand) wrote it), as a resource set under `slot`:
    /// what a kit's scan reads, fetched through a resource cache.
    ///
    /// # Errors
    /// [`Absent`](crate::errors::BunsenErrorCategory::Absent) when the layer's
    /// build binds nothing to `slot`;
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed)
    /// for a layer that isn't a probe's.
    pub fn slot_set(
        &self,
        layer: &OrderedNode,
        slot: &str,
    ) -> BunsenResult<crate::data::resources::ResourceSet> {
        let not_a_probe = || BunsenError::malformed("a layer that holds no probed build");
        let (publisher, namespace) = layer.children().next().ok_or_else(not_a_probe)?;
        let (name, build) = namespace
            .children()
            .find(|(_, b)| b.kind() == Some("build"))
            .ok_or_else(not_a_probe)?;
        let key = build
            .get("$resources")
            .and_then(|r| r.string_field(slot).ok())
            .ok_or_else(|| {
                BunsenError::absent(LookupError::missing(
                    format!("{publisher}/{name}'s slots"),
                    slot,
                ))
            })?;
        let mut fields = build.get(key).ok_or_else(not_a_probe)?.clone().into_value();
        if let Value::Object(map) = &mut fields {
            map.remove("$kind");
        }
        let entry: crate::data::catalog::document::ResourceEntry = serde_json::from_value(fields)
            .or_category_with(
            BunsenErrorCategory::Malformed,
            || format!("the `{key}` resource"),
        )?;
        Ok(entry.to_slot_set(
            &format!("{publisher}/{name}/{key}"),
            slot,
            &self.stack.hub_origins(),
        ))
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
        let stated = match &class {
            Some(class) => {
                let resolved = self
                    .stack
                    .resolve_template_class(&CatalogName::parse(class)?)?;
                if let Some(of) = &resolved.contract
                    && *of != contract
                {
                    return Err(BunsenError::constraint(format!(
                        "the class `{class}` is of `{of}`, not `{}`",
                        request.contract
                    ))
                    .with_blame(BunsenBlame::User));
                }
                (
                    resolved.contract.is_some(),
                    !resolved.memberships.is_empty(),
                )
            }
            None => (false, false),
        };
        let (class_contract, class_joins) = stated;
        let join = match &request.join {
            Some(join) => Some(join.clone()),
            None if class_joins => None,
            None => one(&kin.families, "family", "--join")?,
        };

        let (org, repo_name) = self.repo.repo.split_once('/').ok_or_else(|| {
            BunsenError::constraint(format!("`{}` is not org/repo", self.repo.repo))
                .with_blame(BunsenBlame::User)
        })?;
        let name = request
            .name
            .clone()
            .unwrap_or_else(|| format!("{org}/{repo_name}").to_lowercase());
        let (publisher, build_name) = match name.split('/').collect::<Vec<_>>().as_slice() {
            [publisher, build] => (publisher.to_string(), build.to_string()),
            _ => {
                return Err(BunsenError::constraint(format!(
                    "the build's name `{name}` is not `publisher/build`"
                ))
                .with_blame(BunsenBlame::User));
            }
        };
        CatalogName::parse(&name).map_err(|e| {
            e.blame_passed(BunsenBlame::User)
                .context("the build's name (`--name` sets it)")
        })?;

        let mut resources = Vec::new();
        let mut slots = Vec::new();
        let lineage = self.stack.contract_lineage(&contract);
        let no_slot = |slot: &str| {
            BunsenError::absent(
                LookupError::missing(format!("slot of `{}`", request.contract), slot)
                    .with_candidates(
                        lineage
                            .iter()
                            .flat_map(|(_, c)| c.resources.keys().cloned()),
                    ),
            )
        };
        for (slot, _) in &request.files {
            if !lineage.iter().any(|(_, c)| c.resources.contains_key(slot)) {
                return Err(no_slot(slot).context(format!("`--file {slot}=…`")));
            }
        }
        for (slot, name) in &request.refs {
            if request.files.iter().any(|(s, _)| s == slot) {
                return Err(BunsenError::constraint(format!(
                    "`--file {slot}=…`: the slot is bound to `{name}`"
                ))
                .with_blame(BunsenBlame::User));
            }
            if !lineage.iter().any(|(_, c)| c.resources.contains_key(slot)) {
                return Err(no_slot(slot).context(format!("`{slot}` (bound to `{name}`)")));
            }
        }
        for (slot, spec) in lineage.iter().flat_map(|(_, c)| c.resources.iter()) {
            if let Some((_, name)) = request.refs.iter().find(|(s, _)| s == slot) {
                slots.push((slot.clone(), str_node(name)));
                continue;
            }
            let given = request
                .files
                .iter()
                .find(|(s, _)| s == slot)
                .map(|(_, f)| f.as_str());
            match self.slot_resource(slot, &spec.formats, given)? {
                Some(resource) => {
                    slots.push((slot.clone(), str_node(slot)));
                    resources.push((slot.clone(), resource));
                }
                None if spec.optional => {}
                None => {
                    return Err(BunsenError::constraint(format!(
                        "{}: no file for the slot `{slot}` of `{}` (it takes {})",
                        self.repo.repo,
                        request.contract,
                        spec.formats
                            .iter()
                            .map(|f| format!("`{f}`"))
                            .collect::<Vec<_>>()
                            .join(" or ")
                    ))
                    .with_blame(BunsenBlame::User));
                }
            }
        }

        let mut tags: Vec<(String, Value)> = Vec::new();
        if !self.languages.is_empty() {
            tags.push(("language".into(), serde_json::json!(self.languages)));
        }
        let checkpoint = resources
            .iter()
            .find(|(slot, _)| slot == "checkpoint")
            .map(|(_, node)| node);
        if let Some(parameters) = self.parameters(checkpoint)? {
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
        if !class_contract {
            build.push(("$contract".into(), str_node(&request.contract)));
        }
        if let Some(join) = &join {
            build.push((
                "$join".into(),
                OrderedNode::Seq(vec![str_node(&format!("/{join}"))]),
            ));
        }
        for (tag, value) in tags {
            build.push((tag, OrderedNode::from_serialize(&value)?));
        }
        if !request.args.is_empty() {
            let args = request
                .args
                .iter()
                .map(|(k, v)| Ok((k.clone(), OrderedNode::from_serialize(v)?)))
                .collect::<BunsenResult<Vec<_>>>()?;
            build.push(("$args".into(), OrderedNode::Map(args)));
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

    /// The resource for `slot`: the file `given` names, else the one file
    /// of the repo's that the first of `formats` to take any takes (a
    /// checkpoint's shards aside, which their index names); `None` when no
    /// format takes any.
    ///
    /// Where a format takes several, the file named for the slot
    /// (`config.json` for `config`) is it, else the slot's config, as the Hub
    /// names them (`processor_config.json` for `processor`), else the one
    /// named `model` (the Hub's weights); several still are an error naming
    /// them.
    fn slot_resource(
        &self,
        slot: &str,
        formats: &[String],
        given: Option<&str>,
    ) -> BunsenResult<Option<OrderedNode>> {
        let declared = formats
            .iter()
            .map(|f| self.stack.expect_format(f))
            .collect::<BunsenResult<Vec<_>>>()?;
        let takes = || {
            formats
                .iter()
                .map(|f| format!("`{f}`"))
                .collect::<Vec<_>>()
                .join(" or ")
        };
        if let Some(file) = given {
            if !self.has(file) {
                return Err(BunsenError::absent(
                    LookupError::missing(
                        format!("{}'s files at {}", self.repo.repo, self.repo.revision),
                        file,
                    )
                    .with_candidates(self.listing.keys().cloned()),
                )
                .context(format!("`--file {slot}={file}`")));
            }
            let format = declared.iter().find(|f| f.takes(file)).ok_or_else(|| {
                BunsenError::constraint(format!(
                    "`--file {slot}={file}`: the slot takes {}, and none takes `{file}`",
                    takes()
                ))
                .with_blame(BunsenBlame::User)
            })?;
            return self.resource_for(file, format).map(Some);
        }
        let mut sharded = BTreeSet::new();
        for index in self
            .listing
            .keys()
            .filter(|p| p.ends_with(".safetensors.index.json"))
        {
            sharded.extend(self.shards(index)?);
        }
        for format in declared {
            let candidates: Vec<&String> = self
                .listing
                .keys()
                .filter(|p| format.takes(p) && !sharded.contains(*p))
                .collect();
            let stem = |p: &str| {
                let name = p.rsplit('/').next().unwrap_or(p);
                name.split('.').next().unwrap_or(name).to_string()
            };
            let pick = candidates
                .iter()
                .find(|p| stem(p) == slot)
                .or_else(|| {
                    candidates
                        .iter()
                        .find(|p| stem(p) == format!("{slot}_config"))
                })
                .or_else(|| candidates.iter().find(|p| stem(p) == "model"))
                .or_else(|| (candidates.len() == 1).then(|| &candidates[0]));
            match pick {
                Some(file) => return self.resource_for(file, format).map(Some),
                None if candidates.is_empty() => {}
                None => {
                    return Err(BunsenError::constraint(format!(
                        "{}: the slot `{slot}` could be any of {} (`{}`): name one with \
                         `--file {slot}=PATH`",
                        self.repo.repo,
                        candidates
                            .iter()
                            .map(|c| format!("`{c}`"))
                            .collect::<Vec<_>>()
                            .join(", "),
                        format.name
                    ))
                    .with_blame(BunsenBlame::User));
                }
            }
        }
        Ok(None)
    }

    /// The resource for `file`, in `format`: an index's with its shards.
    fn resource_for(
        &self,
        file: &str,
        format: &crate::data::catalog::document::FormatEntry,
    ) -> BunsenResult<OrderedNode> {
        let shards = match format.name.as_str() {
            "safetensors-index" => Some(self.shards(file)?),
            _ => None,
        };
        Ok(resource_node(file, &format.name, shards))
    }

    /// The shards the safetensors index `index` names, in order.
    fn shards(
        &self,
        index: &str,
    ) -> BunsenResult<Vec<String>> {
        #[derive(Deserialize)]
        struct Index {
            weight_map: BTreeMap<String, String>,
        }
        let bytes = self.file(index)?;
        let index: Index = serde_json::from_slice(&bytes)
            .or_category_with(BunsenErrorCategory::Malformed, || {
                format!("{index}: not an index")
            })?;
        let shards: BTreeSet<String> = index.weight_map.into_values().collect();
        Ok(shards.into_iter().collect())
    }

    /// The parameters of `checkpoint`, a bound resource, from its
    /// safetensors headers' shapes; `None` when it is no safetensors file
    /// or index.
    fn parameters(
        &self,
        checkpoint: Option<&OrderedNode>,
    ) -> BunsenResult<Option<u64>> {
        let Some(checkpoint) = checkpoint else {
            return Ok(None);
        };
        let file = checkpoint.string_field("$file")?.to_string();
        let files = match checkpoint.string_field("$format")? {
            "safetensors" => vec![file],
            "safetensors-index" => self.shards(&file)?,
            _ => return Ok(None),
        };
        let mut total = 0u64;
        for file in files {
            let url = self.repo.file_url_at(&self.origin, &file);
            let head = self.remote.get_prefix(&url, 8)?;
            let len =
                u64::from_le_bytes(head.get(..8).and_then(|b| b.try_into().ok()).ok_or_else(
                    || BunsenError::malformed(format!("{file}: not a safetensors file")),
                )?);
            let bytes = self.remote.get_prefix(&url, 8 + len)?;
            total += safetensors_parameters(&bytes[8..]).map_err(|e| e.context(file))?;
        }
        Ok(Some(total))
    }
}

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
        _ => Err(BunsenError::constraint(format!(
            "the contract's builds are of several: name its {what} with `{flag}` ({})",
            names.iter().cloned().collect::<Vec<_>>().join(", ")
        ))
        .with_blame(BunsenBlame::User)),
    }
}

/// The element count of the tensors a safetensors header lists.
fn safetensors_parameters(header: &[u8]) -> BunsenResult<u64> {
    let header: BTreeMap<String, Value> = serde_json::from_slice(header).or_category(
        BunsenErrorCategory::Malformed,
        "a safetensors header that doesn't read",
    )?;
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
        errors::testing::ErrorMatcher,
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
        remote_with(&[])
    }

    /// [`remote`], its repo holding `extra` too.
    fn remote_with(extra: &[(&str, &'static [u8])]) -> FakeRemote {
        let repo = HubRepo::new("Acme/Qwen3-Tiny", COMMIT);
        let weights: &'static [u8] = Box::leak(checkpoint().into_boxed_slice());
        let mut small: Vec<(&str, &[u8])> = extra.to_vec();
        small.extend_from_slice(&[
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
        ]);
        let mut remote =
            FakeRemote::default().with_repo(&repo, &small, &[("model.safetensors", weights)]);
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
        // The card lists none.
        assert_eq!(build.tag("language"), None);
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

    /// The card's languages are the build's `language`: one or a list, as
    /// canonical BCP 47 tags, those that aren't tags left out.
    #[test]
    fn test_the_cards_languages_are_the_builds() {
        let stack = builtin_stack().unwrap();
        for (card, languages) in [
            (
                r#"["en", "de", "tl", "multilingual"]"#,
                serde_json::json!(["en", "de", "fil"]),
            ),
            (r#""fr""#, serde_json::json!(["fr"])),
        ] {
            let mut remote = remote();
            remote.bodies.insert(
                HubRepo::new("Acme/Qwen3-Tiny", "main").info_url_at(HUB_ORIGIN),
                format!(r#"{{"sha": "{COMMIT}", "cardData": {{"language": {card}}}}}"#)
                    .into_bytes(),
            );
            let probe = HubProbe::open(&remote, &stack, "Acme/Qwen3-Tiny", "main").unwrap();
            let mut extended = stack.clone();
            extended
                .push(
                    PROBED_LAYER,
                    None,
                    BunsenCatalog::from_node(probe.build(&request()).unwrap()).unwrap(),
                )
                .unwrap();
            let build = extended
                .resolve_build(&CatalogName::parse("acme/qwen3-tiny").unwrap())
                .unwrap();
            assert_eq!(build.tag("language"), Some(&languages), "{card}");
        }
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

    /// A slot two files of its format could fill, neither named for it,
    /// needs `--file`; `--file` binds the slot to a file its formats take,
    /// and refuses one they don't or the repo lacks; `--arg` binds an
    /// argument slot.
    #[test]
    fn test_files_and_args() {
        let stack = builtin_stack().unwrap();
        // More JSON files the `config` slot's `json` format takes.
        let remote = remote_with(&[("other.json", b"{}"), ("more.json", b"{}")]);
        let probe = HubProbe::open(&remote, &stack, "Acme/Qwen3-Tiny", "main").unwrap();
        // `config.json` is named for the slot, so it still binds.
        probe.build(&request()).unwrap();

        let refused = |files: Vec<(&str, &str)>| {
            probe
                .build(&HubProbeRequest {
                    files: files
                        .into_iter()
                        .map(|(a, b)| (a.to_string(), b.to_string()))
                        .collect(),
                    ..request()
                })
                .unwrap_err()
                .to_string()
        };
        let missing = refused(vec![("config", "missing.json")]);
        assert!(
            missing.contains("Acme/Qwen3-Tiny's files at") && missing.contains("\"missing.json\""),
            "{missing}"
        );
        assert!(
            refused(vec![("config", "model.safetensors")]).contains("none takes"),
            "a file the slot's formats don't take"
        );
        assert!(refused(vec![("nope", "config.json")]).contains("no slot of `qwen3-lm` \"nope\""));
        let layer = probe
            .build(&HubProbeRequest {
                files: vec![("config".into(), "other.json".into())],
                ..request()
            })
            .unwrap();
        let config = layer
            .at(&["acme".into(), "qwen3-tiny".into(), "config".into()])
            .unwrap();
        assert_eq!(config.string_field("$file").unwrap(), "other.json");

        let layer = probe
            .build(&HubProbeRequest {
                args: vec![("geometry".into(), serde_json::json!({"layers": 4}))],
                ..request()
            })
            .unwrap_err();
        // `qwen3-lm` takes no arguments: the import refuses one.
        assert!(format!("{layer:#}").contains("geometry"), "{layer:#}");
    }

    /// A timm repo on a fake Hub, at `COMMIT`: its `config.json` and its
    /// safetensors.
    fn timm_remote() -> FakeRemote {
        let repo = HubRepo::new("timm/resnet18.a1_in1k", COMMIT);
        let weights: &'static [u8] = Box::leak(checkpoint().into_boxed_slice());
        let mut remote = FakeRemote::default().with_repo(
            &repo,
            &[(
                "config.json",
                br#"{"architecture": "resnet18", "num_classes": 1000}"#,
            )],
            &[("model.safetensors", weights)],
        );
        remote.bodies.insert(
            HubRepo::new("timm/resnet18.a1_in1k", "main").info_url_at(HUB_ORIGIN),
            format!(r#"{{"sha": "{COMMIT}", "cardData": {{"license": "apache-2.0"}}}}"#)
                .into_bytes(),
        );
        remote
    }

    /// A build of a class that states its contract and join restates
    /// neither, and has both through it; a slot bound to a catalog resource
    /// names it in place of a file; a class of another contract is refused.
    #[test]
    fn test_a_class_build_with_refs() {
        let stack = builtin_stack().unwrap();
        let remote = timm_remote();
        let probe = HubProbe::open(&remote, &stack, "timm/resnet18.a1_in1k", "main").unwrap();
        let request = HubProbeRequest {
            contract: "resnet-classifier".into(),
            class: Some("resnet/resnet18".into()),
            name: Some("acme/resnet18-probed".into()),
            refs: vec![
                ("labels".into(), "/imagenet/synsets-1k".into()),
                ("label_names".into(), "/imagenet/lemmas".into()),
            ],
            ..HubProbeRequest::default()
        };
        let source = probe.source(&request).unwrap();
        let node = source
            .at(&["acme".into(), "resnet18-probed".into()])
            .unwrap();
        assert_eq!(
            node.string_field("$template_class").unwrap(),
            "/resnet/resnet18"
        );
        assert!(node.get("$contract").is_none() && node.get("$join").is_none());

        let layer = probe.build(&request).unwrap();
        let mut extended = stack.clone();
        extended
            .push(PROBED_LAYER, None, BunsenCatalog::from_node(layer).unwrap())
            .unwrap();
        let build = extended
            .resolve_build(&CatalogName::parse("acme/resnet18-probed").unwrap())
            .unwrap();
        assert_eq!(build.tag("family"), Some(&serde_json::json!("resnet")));
        assert_eq!(
            build.tag("architecture"),
            Some(&serde_json::json!("resnet18"))
        );
        assert_eq!(
            build.resources.keys().collect::<Vec<_>>(),
            ["checkpoint", "config", "label_names", "labels"]
        );

        let err = probe
            .build(&HubProbeRequest {
                contract: "vit-classifier".into(),
                ..request.clone()
            })
            .unwrap_err();
        assert!(err.to_string().contains("is of"), "{err}");
        let err = probe
            .build(&HubProbeRequest {
                files: vec![("labels".into(), "config.json".into())],
                ..request
            })
            .unwrap_err();
        assert!(err.to_string().contains("bound to"), "{err}");
    }

    /// A slot of a probed layer is its files as a resource set, pinned and
    /// had from the repo at its commit; a slot it binds nothing to is a
    /// lookup error.
    #[test]
    fn test_a_probed_slot_is_a_resource_set() {
        let stack = builtin_stack().unwrap();
        let remote = remote();
        let probe = HubProbe::open(&remote, &stack, "Acme/Qwen3-Tiny", "main").unwrap();
        let layer = probe.expand(&request()).unwrap();
        let set = probe.slot_set(&layer, "checkpoint").unwrap();
        let resource = set.get("checkpoint").unwrap();
        assert_eq!(
            resource.sha256.as_deref(),
            Some(bunsen_fetch::sha256_of_bytes(&checkpoint()).as_str())
        );
        assert!(
            resource
                .sources
                .iter()
                .any(|s| format!("{s:?}").contains(COMMIT)),
            "{resource:?}"
        );
        ErrorMatcher::absent().assert_err(&probe.slot_set(&layer, "nope"));
    }
}
