//! [`CatalogLayerBuilder`]: a catalog layer built from its source.

use alloc::collections::{
    BTreeMap,
    BTreeSet,
};

use bunsen_fetch::sha256_of_bytes;
use icu_locale::{
    Locale,
    LocaleCanonicalizer,
};
use serde_json::{
    Map,
    Value,
};

use super::{
    CatalogRemote,
    config_dtype,
    hub_listing,
};
use crate::{
    data::{
        catalog::{
            BunsenCatalogStack,
            CatalogErrorExt,
            CatalogName,
            CatalogRef,
            document::{
                OWN_RESOURCE,
                OrderedNode,
                ResourceBinding,
            },
        },
        resources::hub::{
            HubEntry,
            HubRepo,
        },
    },
    errors::{
        BunsenBlame,
        BunsenError,
        BunsenResult,
    },
    kits::support::pretrained::{
        Probe,
        ProbeSpec,
        accumulate_probed,
        builtin_probes,
    },
    support::merge_patch,
};

/// The sections the builder gives the base layer, which no source writes:
/// the kits' contracts and the loaders' formats.
#[derive(Clone, Debug)]
pub struct BaseSections {
    /// The `$contracts` section
    /// ([`contracts_section`](crate::kits::support::pretrained::catalog_contracts::contracts_section)).
    pub contracts: OrderedNode,

    /// The `$formats` section
    /// ([`builtin_formats`](crate::data::catalog::builtin::builtin_formats)).
    pub formats: OrderedNode,
}

/// The builder key that names the glob of a repo's branches a `$revisions`
/// table's `$at` was written from.
pub const BRANCHES: &str = "$branches";

/// The formats whose resources are checkpoints: their `$dtype` is the one the
/// build's `config.json` names.
const CHECKPOINT_FORMATS: &[&str] = &["safetensors", "safetensors-index"];

/// The key a preset set's common patch is written under.
const COMMON: &str = "$common";

/// A catalog layer built from its source: the source's builder keys
/// expanded, its pins read from the remotes, and its probes run; what it
/// reads, and how hard it checks.
///
/// A source is a keyed catalog layer
/// ([`catalog_format`](crate::data::catalog::catalog_format))
/// with three things the builder fills in, and strips:
///
/// - **`$hub: {$repo, $revision}` on a build**: the source of each of the
///   build's own resources that writes no `$sources`.
/// - **Pins left out.** A resource or shard had from a `$hub` takes its
///   `$sha256` and `$size` from the repo's listing (an LFS file) or from its
///   bytes (a small file, which is fetched); one had only from URLs must write
///   its `$sha256`, and takes its `$size` from a `HEAD`. A pin the source
///   writes must agree with the one read. A build's safetensors resources take
///   their `$dtype` from the build's `config.json`.
/// - **`$branches` in a build's `$revisions`**: the glob of the repo's branches
///   the table's `$at` was written from ([`BRANCHES`]). A table with
///   `$branches` and no `$at` is refused: `cargo catalog revisions` writes it.
/// - **`$probes: [{$probe, $resource, $into, $token?}]` on a build**: each
///   probe reads the resource bound to the slot `$resource` and patches the
///   build's `$presets`, into `$common` or the presets `$into` names. What
///   probes find accumulates ([`accumulate_probed`]), and the source's own
///   patches are laid over it as merge patches. A build that states none runs
///   its template class's: the nearest in the class's chain that states any,
///   which the layer keeps (a tool probes a build of the class with them). A
///   class's probe of a slot the build binds no resource to is skipped: the
///   build doesn't ship that file. A build binds a slot in its own
///   `$resources`, or through its class chain's `$own`
///   ([`OWN_RESOURCE`](crate::data::catalog::document::OWN_RESOURCE)).
pub struct CatalogLayerBuilder<'a> {
    remote: &'a dyn CatalogRemote,
    /// The layers below, where a build's template class is looked up when
    /// the source doesn't hold it.
    base: Option<&'a BunsenCatalogStack>,
    verify_remote: bool,
    /// The Hub mirror set the layers below declare, tried in order for every
    /// Hub listing and file; the Hub's own origin when empty.
    origins: Vec<String>,
    listings: BTreeMap<HubRepo, BTreeMap<String, HubEntry>>,
    /// The bytes of the files fetched, by the resource's path in the layer.
    fetched: BTreeMap<String, Vec<u8>>,
}

/// A build whose resources are filled before its dtypes and probes are.
#[derive(Clone, Debug)]
struct PendingBuild {
    path: Vec<String>,
    probes: Vec<ProbeSpec>,
    /// The template class it names.
    class: Option<String>,
    /// Whether its probes are its class's: one of a slot it binds no
    /// resource to is skipped (the file is one this build doesn't ship).
    from_class: bool,
    /// The slots its class chain binds to its own resource of the slot's
    /// name ([`OWN_RESOURCE`]).
    own_slots: BTreeSet<String>,
}

impl PendingBuild {
    /// Whether it binds a resource to `slot`: itself, or through its class
    /// chain's [`OWN_RESOURCE`] when it has a resource of the slot's name.
    fn binds(
        &self,
        root: &OrderedNode,
        slot: &str,
    ) -> bool {
        let Some(node) = root.at(&self.path) else {
            return false;
        };
        node.get("$resources").and_then(|r| r.get(slot)).is_some()
            || (self.own_slots.contains(slot)
                && node.get(slot).is_some_and(|r| r.kind() == Some("resource")))
    }
}

/// What a build's template-class chain gives the builder.
#[derive(Debug, Default)]
struct ClassShare {
    /// The probes of the nearest class that states any.
    probes: Option<Vec<ProbeSpec>>,
    /// Each slot the chain binds, by its nearest class's binding: whether
    /// to the build's own resource ([`OWN_RESOURCE`]).
    bound: BTreeMap<String, bool>,
}

impl ClassShare {
    /// Takes one class's bindings of the slots no nearer class binds:
    /// each slot, and whether to the build's own resource.
    fn bind(
        &mut self,
        bindings: impl IntoIterator<Item = (String, bool)>,
    ) {
        for (slot, own) in bindings {
            self.bound.entry(slot).or_insert(own);
        }
    }

    /// What the chain of the class `class` names from the build at `build`
    /// gives it: the probes of the nearest class that states any, and each
    /// slot's nearest binding. A class is looked up from the build's scope
    /// outward, in `root`, else in `base`.
    fn read(
        root: &OrderedNode,
        build: &[String],
        class: &str,
        base: Option<&BunsenCatalogStack>,
    ) -> Result<Self, String> {
        let mut share = Self::default();
        let mut scope = build[..build.len().saturating_sub(1)].to_vec();
        let mut reference = class.to_string();
        // A chain is short; a cycle is the stack's to refuse.
        for _ in 0..64 {
            let Some((path, node)) = find_class(root, &scope, &reference) else {
                share.read_base(base, &scope, &reference);
                return Ok(share);
            };
            let bindings = match node.get("$resources") {
                Some(OrderedNode::Map(slots)) => slots
                    .iter()
                    .map(|(slot, binding)| {
                        let own = matches!(
                            binding,
                            OrderedNode::Scalar(Value::String(b)) if b == OWN_RESOURCE
                        );
                        (slot.clone(), own)
                    })
                    .collect(),
                _ => Vec::new(),
            };
            if share.probes.is_none() {
                share.probes = node
                    .get("$probes")
                    .map(|probes| read_probes(&probes.clone().into_value()))
                    .transpose()
                    .map_err(|e| format!("`{}`: `$probes`: {e}", path.join("/")))?;
            }
            share.bind(bindings);
            match node.string_opt("$base") {
                Ok(Some(next)) => {
                    scope = path[..path.len() - 1].to_vec();
                    reference = next;
                }
                _ => return Ok(share),
            }
        }
        Ok(share)
    }

    /// Takes the chain of the class `reference` names from `scope`, in `base`,
    /// from `scope` outward; nothing when `base` has no such class.
    fn read_base(
        &mut self,
        base: Option<&BunsenCatalogStack>,
        scope: &[String],
        reference: &str,
    ) {
        let Some(stack) = base else {
            return;
        };
        let reference = reference.trim_start_matches('/');
        let chain = (0..=scope.len()).rev().find_map(|depth| {
            let mut name = scope[..depth].join("/");
            if !name.is_empty() {
                name.push('/');
            }
            name.push_str(reference);
            let name = CatalogName::parse(&name).ok()?;
            stack
                .template_chain(&name, Some(&CatalogRef::absolute(name.clone())))
                .ok()
        });
        for link in chain.into_iter().flatten().rev() {
            if self.probes.is_none() && !link.class.probes.is_empty() {
                self.probes = Some(link.class.probes.clone());
            }
            self.bind(
                link.class
                    .resources
                    .iter()
                    .map(|(slot, binding)| (slot.clone(), *binding == ResourceBinding::Own)),
            );
        }
    }

    /// The slots bound to the build's own resource.
    fn own_slots(&self) -> BTreeSet<String> {
        self.bound
            .iter()
            .filter(|(_, own)| **own)
            .map(|(slot, _)| slot.clone())
            .collect()
    }
}

impl<'a> CatalogLayerBuilder<'a> {
    /// A builder reading from `remote`; with `verify_remote`, it fetches every
    /// file and checks its bytes hash to its pin.
    pub fn new(
        remote: &'a dyn CatalogRemote,
        verify_remote: bool,
    ) -> Self {
        Self {
            remote,
            base: None,
            verify_remote,
            origins: Vec::new(),
            listings: BTreeMap::new(),
            fetched: BTreeMap::new(),
        }
    }

    /// The builder, over the layers `base`: a build whose template class
    /// isn't in its source takes the class's probes and bindings from there.
    pub fn with_base(
        mut self,
        base: &'a BunsenCatalogStack,
    ) -> Self {
        self.base = Some(base);
        self
    }

    /// The builder, fetching from the Hub mirror set `origins` in order.
    pub fn with_origins(
        mut self,
        origins: Vec<String>,
    ) -> Self {
        self.origins = origins;
        self
    }

    /// The origins a Hub fetch tries, in order.
    fn hub_origins(&self) -> Vec<String> {
        if self.origins.is_empty() {
            vec![crate::data::resources::hub::HUB_ORIGIN.to_string()]
        } else {
            self.origins.clone()
        }
    }

    /// The first of `fetch`'s answers across the mirror set, or every
    /// mirror's error.
    fn fetch_from_mirrors<T>(
        &self,
        mut fetch: impl FnMut(&str) -> Result<T, String>,
    ) -> Result<T, String> {
        let mut errors = Vec::new();
        for origin in self.hub_origins() {
            match fetch(&origin) {
                Ok(found) => return Ok(found),
                Err(e) => errors.push(e),
            }
        }
        Err(errors.join("; "))
    }

    /// Builds the layer `source` writes. `base`, for the base layer, is the
    /// sections it is given; a source never writes them.
    ///
    /// # Errors
    /// What is wrong with the source, or what the remotes don't agree with,
    /// naming the entry.
    pub fn build(
        &mut self,
        source: OrderedNode,
        base: Option<BaseSections>,
    ) -> BunsenResult<OrderedNode> {
        self.try_build(source, base)
            .map_err(|e| BunsenError::constraint(e).with_blame(BunsenBlame::User))
    }

    fn try_build(
        &mut self,
        mut source: OrderedNode,
        base: Option<BaseSections>,
    ) -> Result<OrderedNode, String> {
        let OrderedNode::Map(root) = &mut source else {
            return Err("a source is a map".into());
        };
        for (section, given) in [
            ("$contracts", "the kits' contracts"),
            ("$formats", "the formats"),
        ] {
            if root.iter().any(|(k, _)| k == section) {
                return Err(format!(
                    "a source writes no `{section}`: the builder gives the base layer {given}"
                ));
            }
        }
        if let Some(base) = base {
            let at = usize::from(root.first().is_some_and(|(k, _)| k == "$description"));
            root.insert(at, ("$formats".to_string(), base.formats));
            root.insert(at, ("$contracts".to_string(), base.contracts));
        }

        let mut pending = Vec::new();
        expand_builds(&mut source, &mut Vec::new(), &mut pending)?;
        for build in &mut pending {
            if let Some(class) = &build.class {
                let share = ClassShare::read(&source, &build.path, class, self.base)
                    .map_err(|e| format!("{}: {e}", build.path.join("/")))?;
                build.own_slots = share.own_slots();
                if build.from_class {
                    build.probes = share.probes.unwrap_or_default();
                }
            }
        }
        self.fill_resources(&mut source, &mut Vec::new())?;
        for build in &pending {
            self.finish_build(&mut source, build)
                .map_err(|e| format!("{}: {e}", build.path.join("/")))?;
        }
        check_languages(&source, &mut Vec::new())?;
        Ok(source)
    }

    fn listing(
        &mut self,
        repo: &HubRepo,
    ) -> Result<&BTreeMap<String, HubEntry>, String> {
        if !self.listings.contains_key(repo) {
            let remote = self.remote;
            let listing = self.fetch_from_mirrors(|origin| {
                hub_listing(remote, repo, origin).map_err(|e| e.to_string())
            })?;
            self.listings.insert(repo.clone(), listing);
        }
        Ok(&self.listings[repo])
    }

    /// Fills every resource's pins, under `node`.
    fn fill_resources(
        &mut self,
        node: &mut OrderedNode,
        path: &mut Vec<String>,
    ) -> Result<(), String> {
        let OrderedNode::Map(entries) = node else {
            return Ok(());
        };
        for (key, child) in entries.iter_mut() {
            if key.starts_with('$') || !child.is_entry() {
                continue;
            }
            path.push(key.clone());
            if child.kind() == Some("resource") {
                self.fill_resource(child, path)
                    .map_err(|e| format!("{}: {e}", path.join("/")))?;
            } else {
                self.fill_resources(child, path)?;
            }
            path.pop();
        }
        Ok(())
    }

    /// Fills one resource's pins: its file's and each shard's.
    fn fill_resource(
        &mut self,
        resource: &mut OrderedNode,
        path: &[String],
    ) -> Result<(), String> {
        let file = resource
            .string_field("$file")
            .map_err(|e| e.problem_message())?
            .to_string();
        let sources = sources_of(resource)?;
        let hub = hub_of(&sources)?;
        if resource.get("$index_width").is_some() {
            return self.fill_templated(resource, &file, hub.as_ref());
        }
        let url = first_url(&sources, hub.as_ref(), &file);

        let pin = self.pin(
            &file,
            resource
                .string_opt("$sha256")
                .map_err(|e| e.problem_message())?,
            resource.u64_opt("$size").map_err(|e| e.problem_message())?,
            hub.as_ref(),
            url.as_deref(),
        )?;
        if let Some(bytes) = pin.bytes {
            self.fetched.insert(path.join("/"), bytes);
        }
        resource.set("$sha256", OrderedNode::Scalar(Value::String(pin.sha256)));
        if let Some(size) = pin.size {
            resource.set("$size", OrderedNode::Scalar(Value::from(size)));
        }

        let Some(OrderedNode::Seq(shards)) = resource.get_mut("$shards") else {
            return Ok(());
        };
        let place_bases: Vec<String> = sources
            .iter()
            .filter_map(|s| s.get("$base_url").and_then(Value::as_str))
            .map(str::to_string)
            .collect();
        for shard in shards.iter_mut() {
            let file = shard
                .string_field("$file")
                .map_err(|e| e.problem_message())?
                .to_string();
            let own = sources_of(shard)?;
            let url = own
                .iter()
                .find_map(|s| s.get("$url").and_then(Value::as_str).map(str::to_string))
                .or_else(|| hub.as_ref().map(|h| h.file_url(&file)))
                .or_else(|| place_bases.first().map(|b| join_url(b, &file)));
            let pin = self
                .pin(
                    &file,
                    shard
                        .string_opt("$sha256")
                        .map_err(|e| e.problem_message())?,
                    shard.u64_opt("$size").map_err(|e| e.problem_message())?,
                    hub.as_ref(),
                    url.as_deref(),
                )
                .map_err(|e| format!("the shard {file}: {e}"))?;
            let size = pin
                .size
                .ok_or_else(|| format!("the shard {file}: no size: write its `$size`"))?;
            shard.set("$sha256", OrderedNode::Scalar(Value::String(pin.sha256)));
            shard.set("$size", OrderedNode::Scalar(Value::from(size)));
        }
        Ok(())
    }

    /// Fills a templated resource's `$shards`: each of its `$count` files,
    /// in index order, pinned from its Hub repo's listing. An `$unpinned`
    /// one lists none.
    fn fill_templated(
        &mut self,
        resource: &mut OrderedNode,
        template: &str,
        hub: Option<&HubRepo>,
    ) -> Result<(), String> {
        if resource
            .get("$unpinned")
            .is_some_and(|n| n.clone().into_value() == Value::Bool(true))
        {
            return Ok(());
        }
        let number = |key: &str| {
            resource
                .get(key)
                .and_then(|n| n.clone().into_value().as_u64())
                .map(|n| n as usize)
                .ok_or_else(|| format!("a templated resource writes `{key}` as a count"))
        };
        let (width, count) = (number("$index_width")?, number("$count")?);
        let hub = hub.ok_or("a templated resource is pinned from its `$hub`'s listing")?;
        let mut shards = Vec::with_capacity(count);
        for index in 0..count {
            let file = template.replace("{index}", &format!("{index:0width$}"));
            let pin = self
                .pin(&file, None, None, Some(hub), Some(&hub.file_url(&file)))
                .map_err(|e| format!("the file {file}: {e}"))?;
            let size = pin
                .size
                .ok_or_else(|| format!("the file {file}: no size"))?;
            let scalar = |v: Value| OrderedNode::Scalar(v);
            shards.push(OrderedNode::Map(vec![
                ("$file".to_string(), scalar(Value::String(file))),
                ("$sha256".to_string(), scalar(Value::String(pin.sha256))),
                ("$size".to_string(), scalar(Value::from(size))),
            ]));
        }
        resource.set("$shards", OrderedNode::Seq(shards));
        Ok(())
    }

    /// One file's pin: what the source writes, reconciled with what the
    /// remotes say.
    fn pin(
        &mut self,
        file: &str,
        written_sha: Option<String>,
        written_size: Option<u64>,
        hub: Option<&HubRepo>,
        url: Option<&str>,
    ) -> Result<Pin, String> {
        let (derived, size, bytes) = match hub {
            Some(repo) => {
                let entry = self
                    .listing(repo)?
                    .get(file)
                    .cloned()
                    .ok_or_else(|| format!("{file} is not in {}'s listing", repo.repo))?;
                match entry.lfs {
                    Some(lfs) => (Some(lfs.oid), Some(lfs.size), None),
                    None => {
                        // A small file: fetched, so its digest is derived and
                        // a probe can read it.
                        let remote = self.remote;
                        let bytes = self.fetch_from_mirrors(|origin| {
                            remote
                                .get(&repo.file_url_at(origin, file))
                                .map_err(|e| e.to_string())
                        })?;
                        (Some(sha256_of_bytes(&bytes)), Some(entry.size), Some(bytes))
                    }
                }
            }
            None => {
                let size = match (written_size, url) {
                    (Some(size), _) => Some(size),
                    (None, Some(url)) => self.remote.head_size(url).map_err(|e| e.to_string())?,
                    (None, None) => None,
                };
                (None, size, None)
            }
        };
        let sha256 = match (written_sha, derived) {
            (Some(w), Some(d)) if w != d => {
                return Err(format!(
                    "{file}: the source's $sha256 {w} disagrees with the remote's {d}"
                ));
            }
            (Some(w), _) => w,
            (None, Some(d)) => d,
            (None, None) => {
                return Err(format!(
                    "{file}: no $sha256: it is not on the Hub, so the source writes one"
                ));
            }
        };
        if let (Some(w), Some(s)) = (written_size, size)
            && w != s
        {
            return Err(format!(
                "{file}: the source's $size {w} disagrees with the remote's {s}"
            ));
        }
        if let Some(url) = url
            && url.contains("openaipublic.azureedge.net")
            && !url.contains(&sha256)
        {
            return Err(format!(
                "{file}: the URL {url} doesn't carry its $sha256 {sha256}"
            ));
        }
        if self.verify_remote {
            let url = url.ok_or_else(|| format!("{file}: no URL to verify"))?;
            let hashed = self.remote.sha256(url).map_err(|e| e.to_string())?;
            if hashed != sha256 {
                return Err(format!("{file}: {url} hashes to {hashed}, not {sha256}"));
            }
        }
        Ok(Pin {
            sha256,
            size: size.or(written_size),
            bytes,
        })
    }

    /// A build's dtypes and probes, once its resources are filled.
    fn finish_build(
        &mut self,
        root: &mut OrderedNode,
        pending: &PendingBuild,
    ) -> Result<(), String> {
        let build_key = pending.path.join("/");
        let build = root.at(&pending.path).ok_or("the build is gone")?;

        // The dtype of its checkpoints, from its own `config.json`.
        let dtype = build
            .children()
            .find(|(_, child)| {
                child.kind() == Some("resource")
                    && child
                        .string_field("$file")
                        .is_ok_and(|f| f == "config.json")
            })
            .and_then(|(name, _)| self.fetched.get(&format!("{build_key}/{name}")))
            .and_then(|bytes| config_dtype(bytes));

        // What its probes find, by where it goes.
        let mut found: BTreeMap<String, Value> = BTreeMap::new();
        if !pending.probes.is_empty() {
            let probes = builtin_probes();
            for spec in &pending.probes {
                if pending.from_class && !pending.binds(root, &spec.slot) {
                    continue;
                }
                let at = format!("the {} probe of `{}`", spec.probe, spec.slot);
                let bytes = self
                    .slot_bytes(root, pending, &spec.slot)
                    .map_err(|e| format!("{at}: {e}"))?;
                let probe: &dyn Probe = probes
                    .iter()
                    .map(Box::as_ref)
                    .find(|p| p.name() == spec.probe)
                    .ok_or_else(|| {
                        let names: Vec<_> = probes.iter().map(|p| p.name()).collect();
                        format!("{at}: no such probe; there are {}", names.join(", "))
                    })?;
                let patch = probe
                    .probe(&bytes, spec)
                    .map_err(|e| format!("{at}: {e}"))?;
                for into in &spec.into {
                    accumulate_probed(
                        found
                            .entry(into.clone())
                            .or_insert_with(|| Value::Object(Map::new())),
                        &patch,
                    );
                }
            }
        }

        let build = root.at_mut(&pending.path).ok_or("the build is gone")?;
        if let Some(dtype) = dtype {
            let OrderedNode::Map(entries) = build else {
                unreachable!("a build is a map")
            };
            for (_, child) in entries.iter_mut() {
                if child.kind() == Some("resource")
                    && child
                        .string_field("$format")
                        .is_ok_and(|f| CHECKPOINT_FORMATS.contains(&f))
                    && child.get("$dtype").is_none()
                {
                    child.set("$dtype", OrderedNode::Scalar(Value::String(dtype.clone())));
                }
            }
        }
        if !found.is_empty() {
            let presets = build.get_or_insert_map("$presets");
            for (into, probed) in found {
                let (slot, key) = if into == COMMON {
                    (&mut *presets, COMMON)
                } else {
                    (presets.get_or_insert_map(&into), "$patch")
                };
                let mut patch = probed;
                if let Some(written) = slot.get(key) {
                    merge_patch::apply(&mut patch, &written.clone().into_value());
                }
                let patch = OrderedNode::from_serialize(&patch).map_err(|e| e.to_string())?;
                slot.set(key, patch);
            }
        }
        Ok(())
    }

    /// The bytes of the resource a build binds to `slot`, itself or through
    /// its class chain's [`OWN_RESOURCE`].
    fn slot_bytes(
        &mut self,
        root: &OrderedNode,
        pending: &PendingBuild,
        slot: &str,
    ) -> Result<Vec<u8>, String> {
        let build = root.at(&pending.path).ok_or("the build is gone")?;
        let reference = build
            .get("$resources")
            .and_then(|r| r.get(slot))
            .and_then(|r| match r {
                OrderedNode::Scalar(Value::String(s)) => Some(s.clone()),
                _ => None,
            });
        let path = match reference {
            Some(reference) => {
                resolve_in_layer(root, &pending.path, &reference).ok_or_else(|| {
                    format!("`{reference}` names no resource in this layer, from the build")
                })?
            }
            None if pending.own_slots.contains(slot) => {
                let mut path = pending.path.clone();
                path.push(slot.to_string());
                root.at(&path)
                    .filter(|n| n.kind() == Some("resource"))
                    .ok_or_else(|| {
                        format!(
                            "its class binds the slot `{slot}` to its own resource, and it has no \
                             resource `{slot}`"
                        )
                    })?;
                path
            }
            None => return Err(format!("the build binds no resource to the slot `{slot}`")),
        };
        let key = path.join("/");
        if let Some(bytes) = self.fetched.get(&key) {
            return Ok(bytes.clone());
        }
        let resource = root.at(&path).ok_or("the resource is gone")?;
        let file = resource
            .string_field("$file")
            .map_err(|e| e.problem_message())?;
        let sources = sources_of(resource)?;
        let url = first_url(&sources, hub_of(&sources)?.as_ref(), file)
            .ok_or_else(|| format!("`{key}` has no URL to fetch"))?;
        let bytes = self.remote.get(&url).map_err(|e| e.to_string())?;
        self.fetched.insert(key, bytes.clone());
        Ok(bytes)
    }
}

/// A file's pin, and its bytes when they were fetched.
struct Pin {
    sha256: String,
    size: Option<u64>,
    bytes: Option<Vec<u8>>,
}

/// Expands each build's `$hub` onto its resources, and takes its
/// `$probes`, under `node`.
fn expand_builds(
    node: &mut OrderedNode,
    path: &mut Vec<String>,
    pending: &mut Vec<PendingBuild>,
) -> Result<(), String> {
    let OrderedNode::Map(entries) = node else {
        return Ok(());
    };
    for (key, child) in entries.iter_mut() {
        if key.starts_with('$') || !child.is_entry() {
            continue;
        }
        path.push(key.clone());
        let at = path.join("/");
        if child.kind() != Some("build") && child.get("$hub").is_some() {
            return Err(format!("{at}: only a build writes `$hub`"));
        }
        if !matches!(child.kind(), Some("build" | "template_class"))
            && child.get("$probes").is_some()
        {
            return Err(format!(
                "{at}: only a build or a template class writes `$probes`"
            ));
        }
        if child.kind() == Some("build") {
            if let Some(hub) = child.take("$hub") {
                let repo = hub_repo(&hub.clone().into_value())
                    .map_err(|e| format!("{at}: `$hub`: {e}"))?;
                let source = hub_source(&repo);
                let OrderedNode::Map(fields) = child else {
                    unreachable!("an entry is a map")
                };
                for (_, resource) in fields.iter_mut() {
                    if resource.kind() == Some("resource") && resource.get("$sources").is_none() {
                        resource.set("$sources", OrderedNode::Seq(vec![source.clone()]));
                    }
                }
            }
            if let Some(table) = child.get_mut("$revisions")
                && table.take(BRANCHES).is_some()
                && table.get("$at").is_none()
            {
                return Err(format!(
                    "{at}: `$revisions` names `{BRANCHES}` and has no `$at`: `cargo catalog \
                     revisions` writes it"
                ));
            }
            let probes = child
                .take("$probes")
                .map(|probes| read_probes(&probes.into_value()))
                .transpose()
                .map_err(|e| format!("{at}: `$probes`: {e}"))?;
            let class = child
                .string_opt("$template_class")
                .map_err(|e| format!("{at}: {}", e.problem_message()))?;
            pending.push(PendingBuild {
                path: path.clone(),
                from_class: probes.is_none(),
                probes: probes.unwrap_or_default(),
                class,
                own_slots: BTreeSet::new(),
            });
        }
        expand_builds(child, path, pending)?;
        path.pop();
    }
    Ok(())
}

fn read_probes(value: &Value) -> Result<Vec<ProbeSpec>, String> {
    serde_json::from_value(value.clone()).map_err(|e| e.to_string())
}

/// The template class `reference` names from `scope`, in `root`: its path
/// and node, looked up from `scope` outward.
fn find_class<'n>(
    root: &'n OrderedNode,
    scope: &[String],
    reference: &str,
) -> Option<(Vec<String>, &'n OrderedNode)> {
    let segments: Vec<String> = reference
        .trim_start_matches('/')
        .split('/')
        .map(str::to_string)
        .collect();
    (0..=scope.len()).rev().find_map(|depth| {
        let mut path = scope[..depth].to_vec();
        path.extend(segments.iter().cloned());
        root.at(&path)
            .filter(|node| node.kind() == Some("template_class"))
            .map(|node| (path, node))
    })
}

fn hub_repo(value: &Value) -> Result<HubRepo, String> {
    let field = |key: &str| {
        value
            .get(key)
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| format!("a hub writes `{key}`"))
    };
    Ok(HubRepo {
        repo: field("$repo")?,
        revision: field("$revision")?,
        dataset: value
            .get("$dataset")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    })
}

fn hub_source(repo: &HubRepo) -> OrderedNode {
    let scalar = |s: &str| OrderedNode::Scalar(Value::String(s.to_string()));
    OrderedNode::Map(vec![(
        "$hub".to_string(),
        OrderedNode::Map(
            [
                ("$repo".to_string(), scalar(&repo.repo)),
                ("$revision".to_string(), scalar(&repo.revision)),
            ]
            .into_iter()
            .chain(repo.dataset.then(|| {
                (
                    "$dataset".to_string(),
                    OrderedNode::Scalar(Value::Bool(true)),
                )
            }))
            .collect(),
        ),
    )])
}

/// A resource's `$sources`, as values.
fn sources_of(node: &OrderedNode) -> Result<Vec<Value>, String> {
    match node.get("$sources") {
        None => Ok(Vec::new()),
        Some(OrderedNode::Seq(items)) => Ok(items.iter().map(|n| n.clone().into_value()).collect()),
        Some(_) => Err("`$sources` is a list".into()),
    }
}

/// The first `$hub` of `sources`.
fn hub_of(sources: &[Value]) -> Result<Option<HubRepo>, String> {
    sources
        .iter()
        .find_map(|s| s.get("$hub"))
        .map(hub_repo)
        .transpose()
}

/// The URL `file` is fetched from first: its own `$url`, else the hub's,
/// else under the first `$base_url`.
fn first_url(
    sources: &[Value],
    hub: Option<&HubRepo>,
    file: &str,
) -> Option<String> {
    sources
        .iter()
        .find_map(|s| s.get("$url").and_then(Value::as_str).map(str::to_string))
        .or_else(|| hub.map(|h| h.file_url(file)))
        .or_else(|| {
            sources
                .iter()
                .find_map(|s| s.get("$base_url").and_then(Value::as_str))
                .map(|b| join_url(b, file))
        })
}

fn join_url(
    base: &str,
    file: &str,
) -> String {
    format!("{}/{file}", base.trim_end_matches('/'))
}

/// The path of the resource `reference` names from the build at
/// `build_path`, among this layer's entries: the first of
/// `build/reference`, `parent/reference`, ..., `reference` that is a
/// resource; from the root alone for a leading `/`.
fn resolve_in_layer(
    root: &OrderedNode,
    build_path: &[String],
    reference: &str,
) -> Option<Vec<String>> {
    let (absolute, reference) = match reference.strip_prefix('/') {
        Some(rest) => (true, rest),
        None => (false, reference),
    };
    let tail: Vec<String> = reference.split('/').map(str::to_string).collect();
    let depths: Vec<usize> = if absolute {
        vec![0]
    } else {
        (0..=build_path.len()).rev().collect()
    };
    depths.into_iter().find_map(|depth| {
        let mut path = build_path[..depth].to_vec();
        path.extend(tail.iter().cloned());
        root.at(&path)
            .filter(|n| n.kind() == Some("resource"))
            .map(|_| path)
    })
}

/// `tag`, canonicalized as BCP 47 (`EN-us` -> `en-US`, `eng` -> `en`).
pub(super) fn canonical_language(tag: &str) -> Result<String, String> {
    let mut locale =
        Locale::try_from_str(tag).map_err(|e| format!("{tag:?} is not a BCP 47 tag: {e:?}"))?;
    LocaleCanonicalizer::new_extended().canonicalize(&mut locale);
    Ok(locale.to_string())
}

/// Refuses a `language` tag whose tags aren't canonical BCP 47, under
/// `node`.
fn check_languages(
    node: &OrderedNode,
    path: &mut Vec<String>,
) -> Result<(), String> {
    let OrderedNode::Map(entries) = node else {
        return Ok(());
    };
    for (key, child) in entries {
        if key == "language" && !child.is_entry() && !path.is_empty() {
            let Value::Array(tags) = child.clone().into_value() else {
                return Err(format!("{}: `language` is a list", path.join("/")));
            };
            for tag in tags {
                let tag = tag.as_str().unwrap_or_default().to_string();
                let canonical =
                    canonical_language(&tag).map_err(|e| format!("{}: {e}", path.join("/")))?;
                if canonical != tag {
                    return Err(format!(
                        "{}: the language {tag:?} is written {canonical:?} in BCP 47",
                        path.join("/")
                    ));
                }
            }
        }
        if key.starts_with('$') || !child.is_entry() {
            continue;
        }
        path.push(key.clone());
        check_languages(child, path)?;
        path.pop();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        data::catalog::BunsenCatalog,
        kits::support::pretrained::catalog_build::testing::FakeRemote,
    };

    const CONFIG: &[u8] = br#"{"torch_dtype": "bfloat16"}"#;
    const GENERATION: &[u8] =
        br#"{"do_sample": true, "eos_token_id": [7, 8], "temperature": 0.6, "top_k": 20}"#;
    const WEIGHTS: &[u8] = b"weights";

    fn repo() -> HubRepo {
        HubRepo::new("o/m", "abc")
    }

    fn fake() -> FakeRemote {
        let mut fake = FakeRemote::default().with_repo(
            &repo(),
            &[
                ("config.json", CONFIG),
                ("generation_config.json", GENERATION),
                ("model.safetensors.index.json", b"{}"),
            ],
            &[
                ("model.safetensors", WEIGHTS),
                ("model-00001.safetensors", b"one"),
                ("model-00002.safetensors", b"two"),
            ],
        );
        fake.bodies
            .insert("https://x.example/v.txt".into(), b"vocab".to_vec());
        fake.sizes.insert("https://x.example/v.txt".into(), 5);
        fake
    }

    fn build(
        remote: &FakeRemote,
        yaml: &str,
    ) -> Result<OrderedNode, String> {
        let node = OrderedNode::from_yaml(yaml).unwrap();
        let built = CatalogLayerBuilder::new(remote, false)
            .build(node, None)
            .map_err(|e| e.to_string())?;
        BunsenCatalog::from_node(built.clone()).map_err(|e| e.to_string())?;
        Ok(built)
    }

    fn at<'n>(
        node: &'n OrderedNode,
        path: &str,
    ) -> &'n OrderedNode {
        let path: Vec<String> = path.split('/').map(str::to_string).collect();
        node.at(&path).unwrap_or_else(|| panic!("no {path:?}"))
    }

    fn value(
        node: &OrderedNode,
        path: &str,
    ) -> Value {
        at(node, path).clone().into_value()
    }

    const LAYER: &str = r#"
$description: "A test layer."
o:
  $kind: namespace
  $merge: update
  m:
    $kind: build
    $description: "M."
    $hub: { $repo: o/m, $revision: abc }
    $resources: { checkpoint: checkpoint, config: config, generation_config: generation_config, vocabulary: vocabulary }
    $probes:
      - { $probe: generation_config, $resource: generation_config, $into: [$common, thinking] }
    $presets:
      $common: { generation: { max_new_tokens: 512 } }
      thinking: { $description: "Think first.", $patch: { generation: { template_kwargs: { enable_thinking: true } } } }
    checkpoint: { $kind: resource, $file: model.safetensors, $format: safetensors }
    config: { $kind: resource, $file: config.json, $format: json }
    generation_config: { $kind: resource, $file: generation_config.json, $format: generation_config.json }
  vocabulary:
    $kind: resource
    $file: v.txt
    $format: text
    $sha256: "SHA"
    $sources: [{ $url: "https://x.example/v.txt" }]
"#;

    fn layer() -> String {
        LAYER.replace("SHA", &sha256_of_bytes(b"vocab"))
    }

    /// A build's `$hub` becomes its resources' source; a Hub file takes its
    /// pins from the listing (LFS) or its bytes (small); a checkpoint takes
    /// the `config.json`'s dtype; a URL-only file keeps its written digest
    /// and takes a `HEAD`'s size; and the builder keys are gone.
    #[test]
    fn test_pins_and_sources() {
        let built = build(&fake(), &layer()).unwrap();
        let m = at(&built, "o/m");
        assert!(m.get("$hub").is_none() && m.get("$probes").is_none());
        assert_eq!(
            value(&built, "o/m/checkpoint/$sources"),
            serde_json::json!([{"$hub": {"$repo": "o/m", "$revision": "abc"}}])
        );
        assert_eq!(
            value(&built, "o/m/checkpoint/$sha256"),
            Value::String(sha256_of_bytes(WEIGHTS))
        );
        assert_eq!(value(&built, "o/m/checkpoint/$size"), 7000);
        assert_eq!(value(&built, "o/m/checkpoint/$dtype"), "bfloat16");
        assert_eq!(
            value(&built, "o/m/config/$sha256"),
            Value::String(sha256_of_bytes(CONFIG))
        );
        assert_eq!(value(&built, "o/m/config/$size"), CONFIG.len());
        assert!(at(&built, "o/m/config").get("$dtype").is_none());
        assert_eq!(value(&built, "o/vocabulary/$size"), 5);
    }

    /// The layer with the build's probes moved to a template class `c` it
    /// names, which `$base`s `root`.
    fn class_layer() -> String {
        layer()
            .replace(
                "    $probes:\n      - { $probe: generation_config, $resource: generation_config, $into: [$common, thinking] }\n",
                "    $template_class: c\n",
            )
            .replace(
                "  vocabulary:\n",
                "  root: { $kind: template_class, $description: Root. }\n  c:\n    $kind: template_class\n    $description: C.\n    $base: root\n    $probes:\n      - { $probe: generation_config, $resource: generation_config, $into: [$common, thinking] }\n  vocabulary:\n",
            )
    }

    /// A build that states no probes runs its template class's, found from
    /// its scope; the class keeps them in the layer. A class that states
    /// none takes its base's.
    #[test]
    fn test_a_build_runs_its_class_probes() {
        let own = build(&fake(), &layer()).unwrap();
        let classed = build(&fake(), &class_layer()).unwrap();
        assert_eq!(value(&classed, "o/m/$presets"), value(&own, "o/m/$presets"));
        assert_eq!(
            value(&classed, "o/c/$probes")[0]["$probe"],
            "generation_config"
        );

        let based = class_layer()
            .replace("    $template_class: c\n", "    $template_class: d\n")
            .replace(
                "  vocabulary:\n",
                "  d: { $kind: template_class, $description: D., $base: c }\n  vocabulary:\n",
            );
        let built = build(&fake(), &based).unwrap();
        assert_eq!(value(&built, "o/m/$presets"), value(&own, "o/m/$presets"));
    }

    /// A class's probe of a slot the build binds no resource to is skipped;
    /// a build's own is refused.
    #[test]
    fn test_a_class_probe_of_an_unbound_slot_is_skipped() {
        let extra =
            "      - { $probe: chat_template, $resource: tokenizer_config, $into: [$common] }\n";
        let classed = class_layer().replace(
            "      - { $probe: generation_config, $resource: generation_config, $into: [$common, thinking] }\n  vocabulary:",
            &format!("      - {{ $probe: generation_config, $resource: generation_config, $into: [$common, thinking] }}\n{extra}  vocabulary:"),
        );
        assert_ne!(classed, class_layer());
        let own = build(&fake(), &layer()).unwrap();
        let built = build(&fake(), &classed).unwrap();
        assert_eq!(value(&built, "o/m/$presets"), value(&own, "o/m/$presets"));

        let stated = layer().replace(
            "      - { $probe: generation_config, $resource: generation_config, $into: [$common, thinking] }\n    $presets",
            &format!("      - {{ $probe: generation_config, $resource: generation_config, $into: [$common, thinking] }}\n{extra}    $presets"),
        );
        assert_ne!(stated, layer());
        let err = build(&fake(), &stated).unwrap_err();
        assert!(
            err.contains("binds no resource to the slot `tokenizer_config`"),
            "{err}"
        );
    }

    /// A class the source doesn't hold is looked up in the layers below.
    #[test]
    fn test_a_class_probes_from_the_layers_below() {
        let mut base = crate::data::catalog::testing::fixtures::example_stack().unwrap();
        base.push_yaml(
            "base",
            "o:\n  $kind: namespace\n  $description: O.\n  c:\n    $kind: template_class\n    $description: C.\n    $probes:\n      - { $probe: generation_config, $resource: generation_config, $into: [$common, thinking] }\n",
        )
        .unwrap();
        let source = class_layer().replace(
            "  root: { $kind: template_class, $description: Root. }\n  c:\n    $kind: template_class\n    $description: C.\n    $base: root\n    $probes:\n      - { $probe: generation_config, $resource: generation_config, $into: [$common, thinking] }\n",
            "",
        );
        let own = build(&fake(), &layer()).unwrap();
        let built = CatalogLayerBuilder::new(&fake(), false)
            .with_base(&base)
            .build(OrderedNode::from_yaml(&source).unwrap(), None)
            .unwrap();
        assert_eq!(value(&built, "o/m/$presets"), value(&own, "o/m/$presets"));

        // Without the layers below, the class has no probes to run.
        let bare = build(&fake(), &source).unwrap();
        assert_ne!(value(&bare, "o/m/$presets"), value(&own, "o/m/$presets"));
    }

    /// A class that binds a slot to each build's own resource (`$own`) binds
    /// it for its probes: in the source, or in the layers below. Unbound, or
    /// `$own` with no such resource, the class's probe of it is skipped.
    #[test]
    fn test_a_class_binds_the_builds_own_resource() {
        let own = build(&fake(), &layer()).unwrap();
        let unbound = class_layer().replace(
            "$resources: { checkpoint: checkpoint, config: config, generation_config: generation_config, vocabulary: vocabulary }",
            "$resources: { checkpoint: checkpoint, config: config, vocabulary: vocabulary }",
        );
        assert_ne!(unbound, class_layer());
        let skipped = build(&fake(), &unbound).unwrap();
        assert_ne!(value(&skipped, "o/m/$presets"), value(&own, "o/m/$presets"));

        let bound = unbound
            .replace(
                "    $base: root\n",
                "    $base: root\n    $resources: { generation_config: $own, tokenizer_config: $own }\n",
            )
            .replace(
                "  vocabulary:\n",
                "      - { $probe: chat_template, $resource: tokenizer_config, $into: [$common] }\n  vocabulary:\n",
            );
        assert_ne!(bound, unbound);
        let built = build(&fake(), &bound).unwrap();
        assert_eq!(value(&built, "o/m/$presets"), value(&own, "o/m/$presets"));
        assert_eq!(value(&built, "o/c/$resources/generation_config"), "$own");

        let mut base = crate::data::catalog::testing::fixtures::example_stack().unwrap();
        base.push_yaml(
            "base",
            "o:\n  $kind: namespace\n  $description: O.\n  c:\n    $kind: template_class\n    $description: C.\n    $resources: { generation_config: $own }\n    $probes:\n      - { $probe: generation_config, $resource: generation_config, $into: [$common, thinking] }\n",
        )
        .unwrap();
        let source = unbound.replace(
            "  root: { $kind: template_class, $description: Root. }\n  c:\n    $kind: template_class\n    $description: C.\n    $base: root\n    $probes:\n      - { $probe: generation_config, $resource: generation_config, $into: [$common, thinking] }\n",
            "",
        );
        assert_ne!(source, unbound);
        let below = CatalogLayerBuilder::new(&fake(), false)
            .with_base(&base)
            .build(OrderedNode::from_yaml(&source).unwrap(), None)
            .unwrap();
        assert_eq!(value(&below, "o/m/$presets"), value(&own, "o/m/$presets"));
    }

    /// A build's `$revisions` passes through, its `$branches` stripped; a
    /// table that names `$branches` and has no `$at` yet is refused. A build
    /// with no `$revisions` is untouched.
    #[test]
    fn test_revision_tables() {
        let commit = "2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b";
        let with = |table: &str| {
            layer().replace(
                "    $hub: { $repo: o/m, $revision: abc }\n",
                &format!("    $hub: {{ $repo: o/m, $revision: abc }}\n    $revisions: {table}\n"),
            )
        };
        let built = build(
            &fake(),
            &with(&format!(
                "{{ $repo: o/m, $branches: \"s*\", $at: {{ s1: \"{commit}\" }} }}"
            )),
        )
        .unwrap();
        assert_eq!(
            value(&built, "o/m/$revisions"),
            serde_json::json!({"$repo": "o/m", "$at": {"s1": commit}})
        );

        let err = build(&fake(), &with("{ $repo: o/m, $branches: \"s*\" }")).unwrap_err();
        assert!(err.contains("`cargo catalog revisions` writes it"), "{err}");

        let plain = build(&fake(), &layer()).unwrap();
        let path: Vec<String> = ["o", "m", "$revisions"].map(str::to_string).into();
        assert!(plain.at(&path).is_none());
    }

    /// Probes patch `$common` and the presets they name; the source's own
    /// patches are laid over what they find.
    #[test]
    fn test_probes_patch_the_presets() {
        let built = build(&fake(), &layer()).unwrap();
        let common = value(&built, "o/m/$presets/$common");
        assert_eq!(common["generation"]["stop_ids"], serde_json::json!([7, 8]));
        assert_eq!(common["generation"]["max_new_tokens"], 512);
        let thinking = value(&built, "o/m/$presets/thinking");
        assert_eq!(thinking["$description"], "Think first.");
        assert_eq!(
            thinking["$patch"]["generation"]["sampling"]["temperature"],
            0.6
        );
        assert_eq!(
            thinking["$patch"]["generation"]["template_kwargs"]["enable_thinking"],
            true
        );
    }

    /// A sharded resource's shards take their pins from the listing too.
    #[test]
    fn test_shards() {
        let yaml = r#"
o:
  $kind: namespace
  m:
    $kind: build
    $description: "M."
    $hub: { $repo: o/m, $revision: abc }
    checkpoint:
      $kind: resource
      $file: model.safetensors.index.json
      $format: safetensors-index
      $shards: [{ $file: model-00001.safetensors }, { $file: model-00002.safetensors }]
    config: { $kind: resource, $file: config.json, $format: json }
"#;
        let built = build(&fake(), yaml).unwrap();
        let shards = value(&built, "o/m/checkpoint/$shards");
        assert_eq!(shards[0]["$sha256"], Value::String(sha256_of_bytes(b"one")));
        assert_eq!(shards[1]["$size"], 3000);
        assert_eq!(value(&built, "o/m/checkpoint/$dtype"), "bfloat16");
    }

    /// The base layer is given its `$contracts` and `$formats` after its
    /// description.
    #[test]
    fn test_the_base_layer_takes_the_contracts_and_formats() {
        let node = OrderedNode::from_yaml("$description: \"Base.\"\n").unwrap();
        let contracts = OrderedNode::from_yaml("c: { $kind: contract, $description: C. }").unwrap();
        let formats = OrderedNode::from_yaml("f: { $description: F., $files: [\"*.f\"] }").unwrap();
        let built = CatalogLayerBuilder::new(&fake(), false)
            .build(node, Some(BaseSections { contracts, formats }))
            .unwrap();
        let OrderedNode::Map(entries) = &built else {
            unreachable!()
        };
        assert_eq!(entries[1].0, "$contracts");
        assert_eq!(entries[2].0, "$formats");
    }

    #[test]
    fn test_refusals() {
        let fake = fake();
        let refused = |yaml: &str, why: &str| {
            let err = build(&fake, yaml).unwrap_err();
            assert!(err.contains(why), "{err}");
        };
        // A file off the Hub with no digest.
        refused(&LAYER.replace("    $sha256: \"SHA\"\n", ""), "writes one");
        // A digest the Hub disagrees with.
        refused(
            &layer().replace(
                "$format: safetensors }",
                &format!("$format: safetensors, $sha256: \"{}\" }}", "b".repeat(64)),
            ),
            "disagrees",
        );
        // A file the Hub doesn't list.
        refused(
            &layer().replace("model.safetensors", "gone.safetensors"),
            "not in o/m",
        );
        // Builder keys on a namespace.
        refused(
            "o: { $kind: namespace, $hub: { $repo: o/m, $revision: abc } }",
            "only a build",
        );
        // A probe of a slot the build doesn't bind.
        refused(
            &layer().replace(
                "$resource: generation_config,",
                "$resource: tokenizer_config,",
            ),
            "no resource to the slot `tokenizer_config`",
        );
        // An unknown probe.
        refused(
            &layer().replace("$probe: generation_config,", "$probe: telepathy,"),
            "no such probe",
        );
        // A language tag that isn't canonical.
        refused(
            "o: { $kind: namespace, m: { $kind: build, $description: M., language: [EN-us] } }",
            "\"en-US\"",
        );
        // A source that writes `$contracts`.
        let err = CatalogLayerBuilder::new(&fake, false)
            .build(OrderedNode::from_yaml("$contracts: {}").unwrap(), None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("writes no `$contracts`"), "{err}");
    }

    /// `--verify-remote` refuses bytes that don't hash to the pin.
    #[test]
    fn test_verify_remote() {
        let stale = LAYER.replace("SHA", &"c".repeat(64));
        assert!(build(&fake(), &stale).is_ok());
        let node = OrderedNode::from_yaml(&stale).unwrap();
        let err = CatalogLayerBuilder::new(&fake(), true)
            .build(node, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("hashes to"), "{err}");
    }

    const DATASET: &str = r#"
$description: "A test layer."
o:
  $kind: namespace
  $merge: update
  set:
    $kind: build
    $description: "A set."
    $hub: { $repo: o/set, $revision: abc, $dataset: true }
    $resources: { shards: shards }
    shards: { $kind: resource, $file: "shard_{index}.parquet", $format: parquet, $index_width: 2, $count: 2 }
  loose:
    $kind: build
    $description: "An unpinned set."
    $hub: { $repo: o/set, $revision: abc, $dataset: true }
    $resources: { shards: shards }
    shards:
      $kind: resource
      $file: "shard_{index}.parquet"
      $format: parquet
      $index_width: 2
      $count: 2
      $unpinned: true
"#;

    /// A templated resource's files are pinned from its dataset repo's
    /// listing, in index order; an `$unpinned` one lists none.
    #[test]
    fn test_a_templated_resource_is_pinned_from_the_listing() {
        let data = HubRepo::new("o/set", "abc").dataset();
        let fake = FakeRemote::default().with_repo(
            &data,
            &[],
            &[("shard_00.parquet", b"a"), ("shard_01.parquet", b"b")],
        );
        let built = build(&fake, DATASET).unwrap();
        let shards = value(&built, "o/set/shards");
        assert_eq!(
            shards["$shards"],
            serde_json::json!([
                {"$file": "shard_00.parquet", "$sha256": sha256_of_bytes(b"a"), "$size": 1000},
                {"$file": "shard_01.parquet", "$sha256": sha256_of_bytes(b"b"), "$size": 1000},
            ])
        );
        assert_eq!(
            shards["$sources"],
            serde_json::json!([{"$hub": {"$repo": "o/set", "$revision": "abc", "$dataset": true}}])
        );
        assert!(value(&built, "o/loose/shards").get("$shards").is_none());

        let missing = FakeRemote::default().with_repo(&data, &[], &[("shard_00.parquet", b"a")]);
        let err = build(&missing, DATASET).unwrap_err();
        assert!(
            err.contains("shard_01.parquet is not in o/set's listing"),
            "{err}"
        );
    }

    /// A Hub listing and its small files are read from the first mirror that
    /// answers; with none answering, every mirror's error is reported.
    #[test]
    fn test_listings_are_read_from_the_mirrors_in_order() {
        let fake = fake();
        let hub = bunsen::data::resources::hub::HUB_ORIGIN.to_string();
        let built = CatalogLayerBuilder::new(&fake, false)
            .with_origins(vec!["https://down.example".into(), hub])
            .build(OrderedNode::from_yaml(&layer()).unwrap(), None)
            .unwrap();
        assert_eq!(
            value(&built, "o/m/config")["$sha256"],
            Value::String(sha256_of_bytes(CONFIG))
        );

        let err = CatalogLayerBuilder::new(&fake, false)
            .with_origins(vec!["https://down.example".into()])
            .build(OrderedNode::from_yaml(&layer()).unwrap(), None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("down.example"), "{err}");
    }
}
