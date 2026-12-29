//! [`BunsenCatalogStack`]: catalogs imported one after another into one
//! materialized state.
//!
//! Importing a catalog applies its occurrences, in order, to the state:
//! `$merge: deny` declares a name (an existing one is a conflict),
//! `$merge: update` updates it as its kind defines, and `$merge: replace`
//! substitutes the occurrence's own fields for the entry's ([`MergeMode`]).
//! The state is then validated as a whole, and the import kept only if it
//! is clean. The state before the import was valid, so every problem found
//! is the importing catalog's, and it is refused whole: the import is
//! undone, and the state is as it was.
//!
//! Queries read the state. References ([`CatalogRef`]) resolve from the
//! entry they are written in, climbing the namespace to the root; the
//! nearest declared name is taken, whatever its kind, and a wrong kind is
//! an error. A name is unique in its scope, and may repeat in other scopes,
//! nested or not. A catalog may not change what an earlier catalog's
//! reference resolves to: a name that would capture one, by being nearer
//! to it, is refused. Only a `replace` changes an entry, and it does so for
//! every reference to it.
//!
//! The imported catalogs are kept, as read, for provenance: each entry
//! records the catalogs that declared, updated and replaced it.

use alloc::collections::{
    BTreeMap,
    BTreeSet,
};
use std::{
    path::{
        Path,
        PathBuf,
    },
    sync::{
        Mutex,
        OnceLock,
        PoisonError,
    },
};

use crate::{
    data::catalog::{
        document::{
            BunsenCatalog,
            CatalogEntry,
            EntryKind,
            FormatEntry,
            GroupEntry,
            Membership,
            MergeMode,
            ResourceBinding,
            ResourceEntry,
            TEMPLATE_CLASS_ROOT,
            TemplateClassEntry,
        },
        error::{
            CatalogErrorExt,
            CatalogRule,
            catalog_error,
            catalog_errors,
        },
        layer::{
            BunsenCatalogLayer,
            LayerEntry,
        },
        name::{
            CatalogName,
            CatalogRef,
            check_segment,
        },
        release_time::ReleaseTime,
        tags::check_value,
    },
    errors::{
        BunsenError,
        BunsenResult,
        ResultContext,
        sys_at,
    },
};

/// One change an import made to an entry: the catalog, and how.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EntryChange {
    /// The index of the imported catalog.
    pub layer: usize,
    /// How its occurrence met the entry.
    pub merge: MergeMode,
}

/// One entry of the state: its name, its fields as merged, and the changes
/// that made them.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterializedEntry {
    /// The full name.
    pub name: CatalogName,
    /// The entry's fields after every import: no children (they are entries
    /// of their own), and `merge` at its default.
    pub entry: CatalogEntry,
    /// The changes, in import order; the first declared it.
    pub history: Vec<EntryChange>,
}

/// An entry of the state.
#[derive(Clone, Copy, Debug)]
pub struct EntryRef<'a> {
    /// The entry.
    pub entry: &'a MaterializedEntry,
}

impl<'a> EntryRef<'a> {
    /// The full name.
    pub fn name(&self) -> &'a CatalogName {
        &self.entry.name
    }

    /// The kind.
    pub fn kind(&self) -> EntryKind {
        self.entry.entry.kind()
    }

    /// The entry's merged fields.
    pub fn body(&self) -> &'a CatalogEntry {
        &self.entry.entry
    }

    /// The group fields, for a `namespace` or `contract`.
    pub fn group(&self) -> Option<&'a GroupEntry> {
        self.entry.entry.as_group()
    }

    /// The changes that made the entry, in import order.
    pub fn history(&self) -> &'a [EntryChange] {
        &self.entry.history
    }

    /// The index of the catalog that declared it.
    pub fn declared_in(&self) -> usize {
        self.entry.history[0].layer
    }
}

/// An occurrence of a name in an imported catalog, as written.
#[derive(Clone, Copy, Debug)]
pub struct Occurrence<'a> {
    /// The index of the catalog.
    pub layer: usize,
    /// The flat entry, as written.
    pub entry: &'a LayerEntry,
}

/// One link of a template-class chain.
#[derive(Clone, Copy, Debug)]
pub struct TemplateLink<'a> {
    /// The class's full name.
    pub name: &'a CatalogName,
    /// The class.
    pub class: &'a TemplateClassEntry,
}

/// The root names no catalog may declare: the resource cache keeps files
/// off the catalog under them (paths').
pub const RESERVED_ROOTS: [&str; 1] = ["given"];

/// Catalogs imported in order, and the state they materialize.
///
/// A stack is `Send` and `Sync`: one imported stack serves every thread's
/// queries (the process catalog's, [`process_catalog`]).
///
/// [`process_catalog`]: crate::data::catalog::process_catalog
#[derive(Clone, Debug, Default)]
pub struct BunsenCatalogStack {
    layers: Vec<BunsenCatalogLayer>,
    entries: Vec<MaterializedEntry>,
    index: BTreeMap<CatalogName, usize>,
    /// Every reference the imported catalogs' validation resolved, by the
    /// entry it is written in, and the entry it resolved to.
    resolved: BTreeMap<(CatalogName, CatalogRef), CatalogName>,
    /// While a catalog is validated, the references it resolves.
    recording: ResolveRecording,
    /// The Hub mirror set ([`hub_origins`](Self::hub_origins)) of the
    /// state, computed on first use; an import takes it out of the state
    /// ([`begin_push`](Self::begin_push)), and puts it back if refused.
    hub_origins_memo: OnceLock<Vec<String>>,
    /// The aliases of each entry an alias names
    /// ([`aliases_by_target`](Self::aliases_by_target)) in the state,
    /// computed on first use; an import takes it out of the state
    /// ([`begin_push`](Self::begin_push)), and puts it back if refused.
    aliases_memo: OnceLock<BTreeMap<CatalogName, Vec<CatalogName>>>,
    /// The entries in each scope ([`children`](Self::children)) of the
    /// state, by index, computed on first use; an import takes it out of
    /// the state ([`begin_push`](Self::begin_push)), and puts it back if
    /// refused.
    children_memo: OnceLock<BTreeMap<CatalogName, Vec<usize>>>,
}

/// The references a catalog's validation resolves
/// ([`BunsenCatalogStack::resolve_ref`]), by the entry each is written in,
/// and the entry it resolved to; off outside a validation.
///
/// Only [`push`](BunsenCatalogStack::push), which holds the stack mutably,
/// turns it on, so a query of a stack shared between threads finds it off
/// and takes no lock.
#[derive(Debug, Default)]
struct ResolveRecording(Option<Mutex<BTreeMap<(CatalogName, CatalogRef), CatalogName>>>);

impl ResolveRecording {
    /// Starts recording, empty.
    fn start(&mut self) {
        self.0 = Some(Mutex::new(BTreeMap::new()));
    }

    /// Stops recording, and gives what it recorded; none when it was off.
    fn finish(&mut self) -> BTreeMap<(CatalogName, CatalogRef), CatalogName> {
        self.0
            .take()
            .map(|recorded| {
                recorded
                    .into_inner()
                    .unwrap_or_else(PoisonError::into_inner)
            })
            .unwrap_or_default()
    }

    /// Records that `reference`, written in `from`, resolved to `found`,
    /// when on.
    fn record(
        &self,
        from: &CatalogName,
        reference: &CatalogRef,
        found: &CatalogName,
    ) {
        if let Some(recorded) = &self.0 {
            recorded
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert((from.clone(), reference.clone()), found.clone());
        }
    }
}

impl Clone for ResolveRecording {
    fn clone(&self) -> Self {
        Self(self.0.as_ref().map(|recorded| {
            Mutex::new(
                recorded
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .clone(),
            )
        }))
    }
}

/// What an import changes in the state, to undo it when the import is
/// refused ([`BunsenCatalogStack::roll_back`]).
struct PushUndo {
    /// The number of entries before the import: the ones after it are the
    /// import's declarations.
    entries: usize,
    /// The earlier entries the import updates or replaces, by index, as
    /// they were.
    changed: BTreeMap<usize, MaterializedEntry>,
    /// The state's Hub mirror set memo.
    hub_origins_memo: OnceLock<Vec<String>>,
    /// The state's alias index memo.
    aliases_memo: OnceLock<BTreeMap<CatalogName, Vec<CatalogName>>>,
    /// The state's scope index memo.
    children_memo: OnceLock<BTreeMap<CatalogName, Vec<usize>>>,
}

impl PushUndo {
    /// Keeps entry `i` as it is, before the import first changes it; an
    /// entry the import declares needs nothing kept.
    fn keep(
        &mut self,
        i: usize,
        entries: &[MaterializedEntry],
    ) {
        if i < self.entries {
            self.changed.entry(i).or_insert_with(|| entries[i].clone());
        }
    }
}

impl BunsenCatalogStack {
    /// An empty stack.
    pub fn new() -> Self {
        Self::default()
    }

    /// Imports `document` as the next catalog, labelled `label`.
    ///
    /// # Errors
    /// Every problem found; the stack is left as it was.
    pub fn push(
        &mut self,
        label: impl Into<String>,
        path: Option<PathBuf>,
        document: BunsenCatalog,
    ) -> BunsenResult<()> {
        let layer = BunsenCatalogLayer::try_new(label, path, document)?;
        let label = layer.label().to_string();
        let declares_contracts = layer.document().contracts.is_some();
        let refusal = match (self.layers.is_empty(), declares_contracts) {
            (true, false) => Some(
                "the base catalog declares `$contracts`, the contracts every build names (it \
                 may be empty)",
            ),
            (false, true) => Some(
                "only the base catalog declares `$contracts`: a contract is an interface \
                 bunsen's loaders implement, and a later catalog can't add one",
            ),
            _ => None,
        };
        if let Some(why) = refusal {
            return Err(catalog_error(CatalogRule::Contract, why).in_layer(&label));
        }
        let declares_formats = layer.document().formats.is_some();
        let refusal = match (self.layers.is_empty(), declares_formats) {
            (true, false) => Some(
                "the base catalog declares `$formats`, the resource formats every resource and \
                 contract slot names (it may be empty)",
            ),
            (false, true) => Some(
                "only the base catalog declares `$formats`: a format is what bunsen's loaders \
                 read, and a later catalog can't add one",
            ),
            _ => None,
        };
        if let Some(why) = refusal {
            return Err(catalog_error(CatalogRule::Reference, why).in_layer(&label));
        }
        if let Some(reserved) = layer.document().entries.iter().find(|e| {
            RESERVED_ROOTS
                .iter()
                .any(|r| e.name().eq_ignore_ascii_case(r))
        }) {
            return Err(catalog_error(
                CatalogRule::Name,
                format!(
                    "`{}` is reserved: the resource cache keeps the files no catalog names \
                     under `given`, so no catalog root is called that",
                    reserved.name()
                ),
            )
            .in_layer(&label));
        }
        catalog_errors(
            format!("the catalog `{label}` is not valid"),
            self.check_case(&layer)
                .into_iter()
                .map(|e| e.in_layer(&label))
                .collect(),
        )?;
        let mut undo = self.begin_push(layer);
        let mut errors = self.apply_top(&mut undo);
        if errors.is_empty() {
            errors = self.check_captures();
        }
        let mut recorded = BTreeMap::new();
        if errors.is_empty() {
            // The validation computes the memos again, so the references
            // they resolve are recorded with the rest.
            self.forget_memos();
            self.recording.start();
            errors = self.validate_top();
            recorded = self.recording.finish();
        }
        if let Err(refusal) = catalog_errors(
            format!("the catalog `{label}` is not valid"),
            errors.into_iter().map(|e| e.in_layer(&label)).collect(),
        ) {
            self.roll_back(undo);
            return Err(refusal);
        }
        // Only `check_captures` reads the record, so the replaced entries'
        // references are dropped, and the validation's kept, once the
        // import is.
        self.forget_replaced();
        self.resolved.extend(recorded);
        Ok(())
    }

    /// Starts an import: takes the state's memos out of it (its entries are
    /// to change) and puts `layer` on top. The returned record holds what
    /// [`roll_back`](Self::roll_back) needs to undo both, and
    /// [`apply_top`](Self::apply_top) adds the earlier entries it changes.
    fn begin_push(
        &mut self,
        layer: BunsenCatalogLayer,
    ) -> PushUndo {
        let undo = PushUndo {
            entries: self.entries.len(),
            changed: BTreeMap::new(),
            hub_origins_memo: core::mem::take(&mut self.hub_origins_memo),
            aliases_memo: core::mem::take(&mut self.aliases_memo),
            children_memo: core::mem::take(&mut self.children_memo),
        };
        self.layers.push(layer);
        undo
    }

    /// Undoes a refused import: the stack is as it was before
    /// [`begin_push`](Self::begin_push).
    ///
    /// The import added its layer, its declarations (each with its index
    /// key) and changed the earlier entries it updates or replaces; it
    /// dropped the memos. The reference record (`resolved`) changes only
    /// once an import is kept, and `recording` is unset after every
    /// validation.
    fn roll_back(
        &mut self,
        undo: PushUndo,
    ) {
        self.layers.pop();
        for declared in self.entries.drain(undo.entries..) {
            self.index.remove(&declared.name);
        }
        for (i, entry) in undo.changed {
            self.entries[i] = entry;
        }
        self.hub_origins_memo = undo.hub_origins_memo;
        self.aliases_memo = undo.aliases_memo;
        self.children_memo = undo.children_memo;
    }

    /// Parses `yaml` and [`push`](Self::push)es it.
    ///
    /// # Errors
    /// A [`CatalogRule::Parse`] problem, or every problem `push` finds.
    pub fn push_yaml(
        &mut self,
        label: impl Into<String>,
        yaml: &str,
    ) -> BunsenResult<()> {
        let label = label.into();
        let document = BunsenCatalog::from_yaml(yaml).map_err(|e| e.in_layer(&label))?;
        self.push(label, None, document)
    }

    /// Reads a YAML (or, by its `.json` extension, JSON) file and pushes it,
    /// labelled by its file stem.
    ///
    /// # Errors
    /// A problem reading or parsing it, or every problem `push` finds.
    pub fn push_file(
        &mut self,
        path: impl AsRef<Path>,
    ) -> BunsenResult<()> {
        let path = path.as_ref();
        let label = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        let text = std::fs::read_to_string(path)
            .map_err(sys_at("read", path))
            .with_context(|| format!("the catalog layer `{label}`"))?;
        let document = if path.extension().is_some_and(|x| x == "json") {
            BunsenCatalog::from_json(&text)
        } else {
            BunsenCatalog::from_yaml(&text)
        }
        .map_err(|e| e.in_layer(&label))?;
        self.push(label, Some(path.to_path_buf()), document)
    }

    /// The imported catalogs, in import order.
    pub fn layers(&self) -> &[BunsenCatalogLayer] {
        &self.layers
    }

    /// Every occurrence of `name` in the imported catalogs, in import order.
    pub fn occurrences<'a>(
        &'a self,
        name: &'a CatalogName,
    ) -> impl Iterator<Item = Occurrence<'a>> + 'a {
        self.layers.iter().enumerate().flat_map(move |(layer, l)| {
            l.entries()
                .iter()
                .filter(move |e| &e.name == name)
                .map(move |entry| Occurrence { layer, entry })
        })
    }

    /// Every entry of the state, in the order the names were declared.
    pub fn declarations(&self) -> impl Iterator<Item = EntryRef<'_>> {
        self.entries.iter().map(|entry| EntryRef { entry })
    }

    /// The entry `name`.
    pub fn declaration(
        &self,
        name: &CatalogName,
    ) -> Option<EntryRef<'_>> {
        self.index.get(name).map(|&i| EntryRef {
            entry: &self.entries[i],
        })
    }

    /// The resource `name`, as merged.
    pub fn resource(
        &self,
        name: &CatalogName,
    ) -> Option<&ResourceEntry> {
        match self.declaration(name)?.body() {
            CatalogEntry::Resource(r) => Some(r),
            _ => None,
        }
    }

    /// Resolves `reference`, written in the entry `from`: the nearest of
    /// its candidates that is declared.
    pub fn resolve_ref(
        &self,
        from: &CatalogName,
        reference: &CatalogRef,
    ) -> Option<EntryRef<'_>> {
        let found = reference
            .candidates(Some(from))
            .into_iter()
            .find_map(|candidate| self.declaration(&candidate));
        if let Some(found) = found {
            self.recording.record(from, reference, found.name());
        }
        found
    }

    /// The references earlier catalogs resolved that now resolve elsewhere:
    /// a name the top catalog adds is nearer to them than what they named.
    fn check_captures(&self) -> Vec<BunsenError> {
        self.resolved
            .iter()
            .filter_map(|((from, reference), target)| {
                let now = self.resolve_ref(from, reference)?;
                (now.name() != target).then(|| {
                    catalog_error(
                        CatalogRule::Conflict,
                        format!(
                            "it would capture `{reference}`, written in `{from}`, which resolves \
                             to `{target}`: a catalog can't change an earlier catalog's reference"
                        ),
                    )
                    .at(now.name())
                })
            })
            .collect()
    }

    /// Drops what the state's memos computed: the state's validation is to
    /// record the references they resolve.
    ///
    /// The scope index ([`children`](Self::children)) resolves no reference,
    /// and is kept.
    fn forget_memos(&mut self) {
        self.hub_origins_memo.take();
        self.aliases_memo.take();
    }

    /// Every entry an alias names, with the aliases that name it in
    /// declaration order; computed once per state.
    ///
    /// Computing it resolves every alias's reference, as a scan of the
    /// aliases does, so a validation that computes it records each one
    /// ([`resolve_ref`](Self::resolve_ref)); the push that validates a
    /// state drops the memo first.
    pub(crate) fn aliases_by_target(&self) -> &BTreeMap<CatalogName, Vec<CatalogName>> {
        self.aliases_memo.get_or_init(|| {
            let mut index: BTreeMap<CatalogName, Vec<CatalogName>> = BTreeMap::new();
            for alias in self.of_kind(EntryKind::Alias) {
                let CatalogEntry::Alias(a) = alias.body() else {
                    continue;
                };
                if let Some(target) = self.resolve_ref(alias.name(), &a.target.path) {
                    index
                        .entry(target.name().clone())
                        .or_default()
                        .push(alias.name().clone());
                }
            }
            index
        })
    }

    /// Drops the recorded references of the entries the top catalog
    /// replaces: their validation records the new fields' references.
    fn forget_replaced(&mut self) {
        let top = self.layers.len() - 1;
        let replaced: BTreeSet<CatalogName> = self.layers[top]
            .entries()
            .iter()
            .filter(|o| o.merge() == MergeMode::Replace)
            .map(|o| o.name.clone())
            .collect();
        self.resolved
            .retain(|(from, _), _| !replaced.contains(from));
    }

    /// Resolves `reference` (as [`resolve_ref`](Self::resolve_ref)) to an
    /// entry of one of `kinds`.
    ///
    /// # Errors
    /// [`CatalogRule::Reference`] when it resolves to nothing, or the
    /// nearest entry it names is of another kind.
    pub fn try_resolve_ref_as(
        &self,
        from: &CatalogName,
        reference: &CatalogRef,
        what: &str,
        kinds: &[EntryKind],
    ) -> BunsenResult<EntryRef<'_>> {
        match self.resolve_ref(from, reference) {
            Some(decl) if kinds.contains(&decl.kind()) => Ok(decl),
            Some(decl) => Err(catalog_error(
                CatalogRule::Reference,
                format!(
                    "`{reference}` resolves to `{}`, which is {}, not {}",
                    decl.name(),
                    with_article(decl.kind().as_str()),
                    with_article(what)
                ),
            )),
            None => Err(catalog_error(
                CatalogRule::Reference,
                format!("no {what} `{reference}` is visible from `{from}`"),
            )),
        }
    }

    /// Resolves the full name `name` to an entry of one of `kinds`.
    pub(crate) fn try_declaration_as(
        &self,
        name: &CatalogName,
        what: &str,
        kinds: &[EntryKind],
    ) -> BunsenResult<EntryRef<'_>> {
        match self.declaration(name) {
            Some(decl) if kinds.contains(&decl.kind()) => Ok(decl),
            Some(decl) => Err(catalog_error(
                CatalogRule::Reference,
                format!(
                    "`{name}` is {}, not {}",
                    with_article(decl.kind().as_str()),
                    with_article(what)
                ),
            )),
            None => Err(catalog_error(
                CatalogRule::Reference,
                format!("no {what} `{name}`"),
            )),
        }
    }

    /// The entries of `kind`.
    pub fn of_kind(
        &self,
        kind: EntryKind,
    ) -> Vec<EntryRef<'_>> {
        self.declarations().filter(|e| e.kind() == kind).collect()
    }

    /// The direct children of `name`: the entries in its scope, in
    /// declaration order.
    pub fn children(
        &self,
        name: &CatalogName,
    ) -> Vec<EntryRef<'_>> {
        self.children_by_scope()
            .get(name)
            .map(|kids| {
                kids.iter()
                    .map(|&i| EntryRef {
                        entry: &self.entries[i],
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The entries in each scope, by index into the state's entries, in
    /// declaration order; computed once per state. A root entry is in no
    /// scope.
    ///
    /// It is computed from the entries' names alone, which only an import
    /// adds to (and a refused import's undo takes away), so the push that
    /// changes the state takes the memo out first.
    fn children_by_scope(&self) -> &BTreeMap<CatalogName, Vec<usize>> {
        self.children_memo.get_or_init(|| {
            let mut index: BTreeMap<CatalogName, Vec<usize>> = BTreeMap::new();
            for (i, entry) in self.entries.iter().enumerate() {
                if let Some(scope) = entry.name.scope() {
                    index.entry(scope).or_default().push(i);
                }
            }
            index
        })
    }

    /// The facet a group declares itself in, resolved from the group.
    pub fn group_facet(
        &self,
        group: EntryRef<'_>,
    ) -> Option<CatalogName> {
        let facet = group.group()?.facet.as_ref()?;
        self.resolve_ref(group.name(), facet)
            .filter(|d| d.kind() == EntryKind::Facet)
            .map(|d| d.name().clone())
    }

    /// The groups of `facet` ("all families"): the groups that declare it
    /// as their own facet. Their members are not among them.
    pub fn facet_groups(
        &self,
        facet: &CatalogName,
    ) -> Vec<EntryRef<'_>> {
        self.declarations()
            .filter(|e| self.group_facet(*e).as_ref() == Some(facet))
            .collect()
    }

    /// The builds that are members of `group`, directly or through other
    /// groups or their template-class chains.
    pub fn members_of(
        &self,
        group: &CatalogName,
    ) -> Vec<CatalogName> {
        self.of_kind(EntryKind::Build)
            .into_iter()
            .filter(|b| self.build_memberships(b.name()).contains(group))
            .map(|b| b.name().clone())
            .collect()
    }

    /// The builds in some group of `facet` ("things in families", as
    /// against [`facet_groups`](Self::facet_groups), "all families").
    pub fn builds_in_facet(
        &self,
        facet: &CatalogName,
    ) -> Vec<CatalogName> {
        let groups: BTreeSet<CatalogName> = self
            .facet_groups(facet)
            .iter()
            .map(|g| g.name().clone())
            .collect();
        self.of_kind(EntryKind::Build)
            .into_iter()
            .filter(|b| {
                self.build_memberships(b.name())
                    .iter()
                    .any(|m| groups.contains(m))
            })
            .map(|b| b.name().clone())
            .collect()
    }

    /// The groups an entry is directly in: its naming scope, when that is a
    /// group, and the groups it joins. A build's template-class chain
    /// contributes its classes' joins. References that don't resolve to a
    /// group are skipped (validation reports them).
    pub(crate) fn direct_groups(
        &self,
        entry: EntryRef<'_>,
    ) -> Vec<CatalogName> {
        let (scope, mut joins) = self.direct_groups_split(entry);
        joins.splice(0..0, scope);
        joins
    }

    /// [`direct_groups`](Self::direct_groups), split: the naming scope, when
    /// it is a group, and the groups the entry joins.
    pub(crate) fn direct_groups_split(
        &self,
        entry: EntryRef<'_>,
    ) -> (Option<CatalogName>, Vec<CatalogName>) {
        let scope = entry
            .name()
            .scope()
            .filter(|scope| self.declaration(scope).is_some_and(|d| d.kind().is_group()));
        let mut out = Vec::new();
        let mut join = |from: &CatalogName, refs: &mut dyn Iterator<Item = &CatalogRef>| {
            for r in refs {
                if let Some(d) = self.resolve_ref(from, r)
                    && d.kind().is_group()
                {
                    out.push(d.name().clone());
                }
            }
        };
        match entry.body() {
            CatalogEntry::Namespace(g) => join(entry.name(), &mut g.join.iter()),
            CatalogEntry::Release(r) => join(entry.name(), &mut r.join.iter()),
            CatalogEntry::Build(b) => {
                join(entry.name(), &mut b.join.iter().map(Membership::group));
                if let Ok(chain) = self.template_chain(entry.name(), b.template_class.as_ref()) {
                    for link in chain {
                        join(link.name, &mut link.class.join.iter());
                    }
                }
            }
            _ => {}
        }
        (scope, out)
    }

    /// Every group reached from `naming`, the groups an entry is in by its
    /// naming scope, and `joined`, the groups it joins. A group reached by
    /// naming brings its own naming scope and its joins; a group reached by a
    /// join brings its joins, but not its naming scope: joining a family
    /// (`qwen/qwen3`) doesn't make a member of its publisher (`qwen`).
    pub(crate) fn membership_closure(
        &self,
        naming: Vec<CatalogName>,
        joined: Vec<CatalogName>,
    ) -> BTreeSet<CatalogName> {
        let mut seen = BTreeSet::new();
        let mut climbed = BTreeSet::new();
        let mut todo: Vec<(CatalogName, bool)> = naming
            .into_iter()
            .map(|n| (n, true))
            .chain(joined.into_iter().map(|n| (n, false)))
            .collect();
        while let Some((name, by_naming)) = todo.pop() {
            let Some(decl) = self.declaration(&name) else {
                continue;
            };
            if !decl.kind().is_group() {
                continue;
            }
            let first = seen.insert(name.clone());
            let climb = by_naming && climbed.insert(name);
            if !first && !climb {
                continue;
            }
            let (scope, joins) = self.direct_groups_split(decl);
            if first {
                todo.extend(joins.into_iter().map(|n| (n, false)));
            }
            if climb && let Some(scope) = scope {
                todo.push((scope, true));
            }
        }
        seen
    }

    /// The groups `entry` is in: its naming scope's, and its joins'
    /// ([`membership_closure`](Self::membership_closure)).
    pub(crate) fn memberships_of(
        &self,
        entry: EntryRef<'_>,
    ) -> BTreeSet<CatalogName> {
        let (scope, joins) = self.direct_groups_split(entry);
        self.membership_closure(scope.into_iter().collect(), joins)
    }

    /// Every group the build `name` is in.
    pub fn build_memberships(
        &self,
        name: &CatalogName,
    ) -> BTreeSet<CatalogName> {
        match self.declaration(name) {
            Some(decl) => self.memberships_of(decl),
            None => BTreeSet::new(),
        }
    }

    /// The template-class chain that `start` (written in `from`) names, up
    /// to [`TEMPLATE_CLASS_ROOT`], root first. With no `start`, the chain is
    /// the root alone. Each class's `base` resolves from that class.
    ///
    /// # Errors
    /// [`CatalogRule::Reference`] when a link names no template class
    /// or the root isn't declared; [`CatalogRule::Structure`] on a
    /// cycle.
    pub fn template_chain(
        &self,
        from: &CatalogName,
        start: Option<&CatalogRef>,
    ) -> BunsenResult<Vec<TemplateLink<'_>>> {
        let root = CatalogName::root(TEMPLATE_CLASS_ROOT).expect("a legal segment");
        let class_kind = [EntryKind::TemplateClass];
        let the_root = || {
            self.declaration(&root)
                .filter(|d| d.kind() == EntryKind::TemplateClass)
                .ok_or_else(|| {
                    catalog_error(
                        CatalogRule::Reference,
                        format!("no template class `{root}` (the prelude declares it)"),
                    )
                })
        };
        let mut next = match start {
            Some(r) => self.try_resolve_ref_as(from, r, "template class", &class_kind)?,
            None => the_root()?,
        };
        let mut chain: Vec<TemplateLink<'_>> = Vec::new();
        loop {
            if chain.iter().any(|l| l.name == next.name()) {
                return Err(catalog_error(
                    CatalogRule::Structure,
                    format!("the template-class chain loops at `{}`", next.name()),
                ));
            }
            let CatalogEntry::TemplateClass(class) = next.body() else {
                unreachable!("expected a template class");
            };
            chain.push(TemplateLink {
                name: next.name(),
                class,
            });
            if next.name() == &root {
                break;
            }
            next = match &class.base {
                Some(base) => {
                    self.try_resolve_ref_as(next.name(), base, "template class", &class_kind)?
                }
                None => the_root()?,
            };
        }
        chain.reverse();
        Ok(chain)
    }

    /// The members of the `release` group `group`, ordered by release time.
    ///
    /// # Errors
    /// [`CatalogRule::Reference`] when `group` isn't a release group.
    pub fn releases(
        &self,
        group: &CatalogName,
    ) -> BunsenResult<Vec<(CatalogName, ReleaseTime)>> {
        self.try_declaration_as(group, "release group", &[EntryKind::Release])?;
        let mut out: Vec<(CatalogName, ReleaseTime)> = self
            .of_kind(EntryKind::Build)
            .into_iter()
            .filter_map(|b| {
                let CatalogEntry::Build(build) = b.body() else {
                    return None;
                };
                build.join.iter().find_map(|m| match m {
                    Membership::Release(r)
                        if self
                            .resolve_ref(b.name(), &r.group)
                            .is_some_and(|d| d.name() == group) =>
                    {
                        ReleaseTime::parse(&r.released)
                            .ok()
                            .map(|t| (b.name().clone(), t))
                    }
                    _ => None,
                })
            })
            .collect();
        out.sort_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));
        Ok(out)
    }

    /// The latest member of the release group `group`.
    ///
    /// # Errors
    /// As [`releases`](Self::releases).
    pub fn latest(
        &self,
        group: &CatalogName,
    ) -> BunsenResult<Option<CatalogName>> {
        Ok(self.releases(group)?.pop().map(|(name, _)| name))
    }

    /// The label of the catalog an entry was declared in.
    fn declared_label(
        &self,
        entry: EntryRef<'_>,
    ) -> &str {
        self.layers[entry.declared_in()].label()
    }

    /// The names `layer` writes in another case than the stack, or than
    /// itself, writes them: a catalog cases a name consistently, so a
    /// lookup that ignores case finds one entry.
    fn check_case(
        &self,
        layer: &BunsenCatalogLayer,
    ) -> Vec<BunsenError> {
        let mut seen: BTreeMap<String, CatalogName> = self
            .declarations()
            .map(|d| (d.name().to_string().to_ascii_lowercase(), d.name().clone()))
            .collect();
        let mut errors = Vec::new();
        for occurrence in layer.entries() {
            let name = &occurrence.name;
            match seen.get(&name.to_string().to_ascii_lowercase()) {
                Some(first) if first != name => errors.push(
                    catalog_error(
                        CatalogRule::Conflict,
                        format!(
                            "`{name}` and `{first}` differ only in case: a name is written in \
                             one case throughout"
                        ),
                    )
                    .at(name),
                ),
                Some(_) => {}
                None => {
                    seen.insert(name.to_string().to_ascii_lowercase(), name.clone());
                }
            }
        }
        errors
    }

    /// Applies the top catalog's occurrences, in order, to the state, and
    /// keeps in `undo` each earlier entry as it was before it changes.
    /// [`begin_push`](Self::begin_push) has taken the state's memos out.
    fn apply_top(
        &mut self,
        undo: &mut PushUndo,
    ) -> Vec<BunsenError> {
        let top = self.layers.len() - 1;
        let occurrences: Vec<LayerEntry> = self.layers[top].entries().to_vec();
        let mut errors = Vec::new();
        let mut replaced: BTreeSet<CatalogName> = BTreeSet::new();
        for occurrence in occurrences {
            let name = occurrence.name.clone();
            let merge = occurrence.merge();
            let change = EntryChange { layer: top, merge };
            let mut fields = occurrence.entry.clone();
            reset_merge(&mut fields);
            let at = |e: BunsenError| e.at(&name);
            let existing = self.index.get(&name).copied();
            match (merge, existing) {
                (MergeMode::Deny, None) => {
                    self.index.insert(name.clone(), self.entries.len());
                    self.entries.push(MaterializedEntry {
                        name,
                        entry: fields,
                        history: vec![change],
                    });
                }
                (MergeMode::Deny, Some(i)) => {
                    let first = EntryRef {
                        entry: &self.entries[i],
                    };
                    errors.push(at(catalog_error(
                        CatalogRule::Conflict,
                        format!(
                            "`{name}` is already declared in `{}`, as {}",
                            self.declared_label(first),
                            with_article(first.kind().as_str())
                        ),
                    )));
                }
                (MergeMode::Update | MergeMode::Replace, None) => {
                    let verb = if merge == MergeMode::Update {
                        "updates"
                    } else {
                        "replaces"
                    };
                    errors.push(at(catalog_error(
                        CatalogRule::Merge,
                        format!("{verb} `{name}`, which no earlier catalog or this one declares"),
                    )));
                }
                (MergeMode::Update | MergeMode::Replace, Some(i))
                    if self.entries[i].entry.kind() != fields.kind() =>
                {
                    let (verb, rule) = if merge == MergeMode::Update {
                        ("updates", "")
                    } else {
                        ("replaces", ": a replacement keeps the kind")
                    };
                    errors.push(at(catalog_error(
                        CatalogRule::Merge,
                        format!(
                            "{verb} `{name}` as {}, but it is declared {}{rule}",
                            with_article(fields.kind().as_str()),
                            with_article(self.entries[i].entry.kind().as_str())
                        ),
                    )));
                }
                (MergeMode::Replace, Some(i)) => {
                    if !replaced.insert(name.clone()) {
                        errors.push(at(catalog_error(
                            CatalogRule::Merge,
                            format!("`{name}` is replaced twice in one catalog"),
                        )));
                        continue;
                    }
                    undo.keep(i, &self.entries);
                    self.entries[i].entry = fields;
                    self.entries[i].history.push(change);
                }
                (MergeMode::Update, Some(i)) => {
                    undo.keep(i, &self.entries);
                    match update(&mut self.entries[i].entry, &fields) {
                        Ok(()) => self.entries[i].history.push(change),
                        Err(e) => errors.push(at(e)),
                    }
                }
            }
        }
        errors
    }

    /// Validates the state after the top catalog is applied.
    fn validate_top(&self) -> Vec<BunsenError> {
        let top = self.layers.len() - 1;
        let occurrences: Vec<&LayerEntry> = self.layers[top].entries().iter().collect();
        let mut errors = Vec::new();
        for occurrence in &occurrences {
            let Some(entry) = self.declaration(&occurrence.name) else {
                continue;
            };
            let at = |e: BunsenError| e.at(entry.name());
            match occurrence.merge() {
                MergeMode::Deny | MergeMode::Replace => {
                    errors.extend(self.check_naming_scope(entry).into_iter().map(at));
                    errors.extend(self.check_declaration(entry).into_iter().map(at));
                }
                MergeMode::Update => {
                    errors.extend(self.check_update(entry, occurrence).into_iter().map(at));
                    if entry.kind() == EntryKind::Alias {
                        errors.extend(self.check_declaration(entry).into_iter().map(at));
                    }
                }
            }
        }
        let builds = self.builds_to_validate();
        for build in &builds {
            if let Err(found) = self.resolve_build(build) {
                errors.extend(found.members());
            }
        }
        errors.extend(self.check_release_order(&builds));
        errors
    }

    /// The builds the top catalog's validation resolves: the builds it
    /// declares, or every build when it replaces an entry or updates one
    /// that isn't a namespace.
    ///
    /// A build's resolution reads its own fields and its own resources, the
    /// groups of its scope and their joins, its template-class chain, and
    /// the entries its references name. A replacement, or an update of an
    /// alias, a resource or a build (whose new children its resolution
    /// reads as its own), can change what an existing build reads, so
    /// every build is resolved again.
    ///
    /// A namespace update changes no entry: [`update`] lets it carry only
    /// its `$kind`, a `$facet` it expects (checked, not set) and children,
    /// and leaves the namespace as declared. Each child is an occurrence of
    /// its own, judged by its own merge mode, so a namespace update weighs
    /// here as a catalog that only declares new entries does: the builds
    /// it declares are resolved, and an earlier build's resolution is
    /// unchanged, because a declared entry can't take an earlier reference
    /// ([`check_captures`](Self::check_captures) refuses one that would).
    fn builds_to_validate(&self) -> BTreeSet<CatalogName> {
        let top = self.layers.len() - 1;
        let mut builds: BTreeSet<CatalogName> = BTreeSet::new();
        for occurrence in self.layers[top].entries() {
            let Some(entry) = self.declaration(&occurrence.name) else {
                continue;
            };
            match occurrence.merge() {
                MergeMode::Deny => {
                    if entry.kind() == EntryKind::Build {
                        builds.insert(entry.name().clone());
                    }
                }
                MergeMode::Update if entry.kind() == EntryKind::Namespace => {}
                MergeMode::Replace | MergeMode::Update => {
                    return self
                        .of_kind(EntryKind::Build)
                        .iter()
                        .map(|b| b.name().clone())
                        .collect();
                }
            }
        }
        builds
    }

    /// What an update checks against the state: a namespace's expected
    /// facet. (What it may state is checked as it is applied.)
    fn check_update(
        &self,
        entry: EntryRef<'_>,
        occurrence: &LayerEntry,
    ) -> Vec<BunsenError> {
        let CatalogEntry::Namespace(group) = &occurrence.entry else {
            return Vec::new();
        };
        let Some(expected) = &group.facet else {
            return Vec::new();
        };
        match self.try_resolve_ref_as(entry.name(), expected, "facet", &[EntryKind::Facet]) {
            Err(e) => vec![e],
            Ok(expected) => {
                let declared = self.group_facet(entry);
                if declared.as_ref() == Some(expected.name()) {
                    Vec::new()
                } else {
                    let declared = declared.map_or("no facet".to_string(), |f| format!("`{f}`"));
                    vec![catalog_error(
                        CatalogRule::Merge,
                        format!(
                            "expects `{}` in the facet `{}`, but it is declared with {declared}",
                            entry.name(),
                            expected.name()
                        ),
                    )]
                }
            }
        }
    }

    fn check_naming_scope(
        &self,
        entry: EntryRef<'_>,
    ) -> Vec<BunsenError> {
        let Some(scope) = entry.name().scope() else {
            return Vec::new();
        };
        // The layer placed contracts and types in `$contracts` and in
        // contracts; the section's root is no entry.
        if scope == CatalogName::contracts_root() {
            return Vec::new();
        }
        let child_of_build = matches!(
            entry.kind(),
            EntryKind::Resource | EntryKind::Tag | EntryKind::Axis
        );
        match self.declaration(&scope) {
            Some(decl) if decl.kind().is_container_group() => Vec::new(),
            Some(decl) if decl.kind() == EntryKind::Contract => Vec::new(),
            Some(decl) if decl.kind() == EntryKind::Build && child_of_build => Vec::new(),
            Some(decl) => vec![catalog_error(
                CatalogRule::Structure,
                format!(
                    "{} can't hold {}",
                    with_article(decl.kind().as_str()),
                    with_article(entry.kind().as_str())
                ),
            )],
            None => vec![catalog_error(
                CatalogRule::Reference,
                format!("its scope `{scope}` is not declared"),
            )],
        }
    }

    fn check_declaration(
        &self,
        entry: EntryRef<'_>,
    ) -> Vec<BunsenError> {
        let mut errors = Vec::new();
        fn push<T>(
            errors: &mut Vec<BunsenError>,
            r: BunsenResult<T>,
        ) {
            if let Err(e) = r {
                errors.push(e);
            }
        }
        let described = |d: &str| {
            if d.trim().is_empty() {
                Err(catalog_error(
                    CatalogRule::Structure,
                    "it has no description",
                ))
            } else {
                Ok(())
            }
        };
        let from = entry.name();
        match entry.body() {
            CatalogEntry::Namespace(g) => {
                push(
                    &mut errors,
                    described(g.description.as_deref().unwrap_or("")),
                );
                if let Some(facet) = &g.facet {
                    push(
                        &mut errors,
                        self.try_resolve_ref_as(from, facet, "facet", &[EntryKind::Facet]),
                    );
                }
                for joined in &g.join {
                    push(&mut errors, self.check_plain_join(from, joined));
                }
                for tag in &g.requires {
                    push(
                        &mut errors,
                        self.try_resolve_ref_as(
                            from,
                            tag,
                            "tag",
                            &[EntryKind::Tag, EntryKind::Axis],
                        ),
                    );
                }
                errors.extend(self.check_join_cycle(entry));
                errors.extend(self.check_facet_nesting(entry));
            }
            CatalogEntry::Contract(c) => {
                push(&mut errors, described(&c.description));
                errors.extend(self.check_contract(entry, c));
                for (slot, spec) in &c.resources {
                    for format in &spec.formats {
                        push(
                            &mut errors,
                            self.try_format(format)
                                .map_err(|e| e.context(format!("the resource slot `{slot}`"))),
                        );
                    }
                }
            }
            CatalogEntry::Type(t) => {
                push(&mut errors, described(&t.description));
                push(&mut errors, self.resolve_type(from, &t.type_expr));
            }
            CatalogEntry::Release(r) => {
                push(&mut errors, described(&r.description));
                for joined in &r.join {
                    push(&mut errors, self.check_plain_join(from, joined));
                }
                errors.extend(self.check_join_cycle(entry));
            }
            CatalogEntry::Facet(f) => {
                push(&mut errors, described(&f.description));
                push(&mut errors, entry.name().check_not_reserved_tag());
            }
            CatalogEntry::Tag(t) => {
                push(&mut errors, described(&t.description));
                push(&mut errors, entry.name().check_not_reserved_tag());
                if matches!(
                    t.tag_type,
                    crate::data::catalog::document::TypeExpr::Primitive(
                        crate::data::catalog::document::Primitive::Bool
                    )
                ) {
                    push(&mut errors, entry.name().check_positive_bool("tag"));
                }
                push(&mut errors, self.resolve_type(from, &t.tag_type));
            }
            CatalogEntry::Axis(a) => {
                push(&mut errors, described(&a.description));
                push(&mut errors, entry.name().check_not_reserved_tag());
                if a.axis == crate::data::catalog::document::AxisKind::Bool {
                    push(&mut errors, entry.name().check_positive_bool("axis"));
                }
                let problem = match a.axis {
                    crate::data::catalog::document::AxisKind::Bool if !a.members.is_empty() => {
                        Some("a bool axis's members are generated, never written")
                    }
                    crate::data::catalog::document::AxisKind::Categorical
                        if a.members.len() < 2 =>
                    {
                        Some("a categorical axis has two or more members")
                    }
                    _ => None,
                };
                if let Some(problem) = problem {
                    push::<()>(
                        &mut errors,
                        Err(catalog_error(CatalogRule::Preset, problem)),
                    );
                }
                let mut seen = BTreeSet::new();
                for member in &a.members {
                    push(&mut errors, check_segment(member));
                    if !seen.insert(member) {
                        push::<()>(
                            &mut errors,
                            Err(catalog_error(
                                CatalogRule::Preset,
                                format!("the member `{member}` is listed twice"),
                            )),
                        );
                    }
                }
            }
            CatalogEntry::Alias(a) => {
                if a.target.kind == EntryKind::Alias {
                    push::<()>(
                        &mut errors,
                        Err(catalog_error(
                            CatalogRule::Reference,
                            "an alias names an entry, not another alias",
                        )),
                    );
                } else {
                    push(
                        &mut errors,
                        self.try_resolve_ref_as(
                            from,
                            &a.target.path,
                            a.target.kind.as_str(),
                            &[a.target.kind],
                        ),
                    );
                }
            }
            CatalogEntry::Resource(r) => {
                push(&mut errors, self.try_format(&r.format));
                let mut bad = |m: String| {
                    errors.push(catalog_error(CatalogRule::Structure, m));
                };
                if let Err(why) = check_file_path(&r.file) {
                    bad(why);
                }
                let placeholder = crate::data::datasets::INDEX_PLACEHOLDER;
                match (r.index_width, r.count) {
                    (Some(_), Some(count)) => {
                        if r.file.matches(placeholder).count() != 1 {
                            bad(format!(
                                "a templated resource's `$file` writes `{placeholder}` exactly once"
                            ));
                        }
                        if count == 0 {
                            bad("a templated resource has at least one file (`$count`)".into());
                        }
                        if r.sha256.is_some() || r.size.is_some() {
                            bad(
                                "a templated resource pins its files in `$shards`, not itself"
                                    .into(),
                            );
                        }
                        if r.unpinned && !r.shards.is_empty() {
                            bad("an `$unpinned` resource lists no `$shards`".into());
                        }
                        if !r.shards.is_empty() {
                            let expected: Vec<String> =
                                (0..count).map(|i| r.templated_file(i)).collect();
                            let listed: Vec<&str> =
                                r.shards.iter().map(|s| s.file.as_str()).collect();
                            if listed != expected.iter().map(String::as_str).collect::<Vec<_>>() {
                                bad(format!(
                                    "a templated resource's `$shards` are its `{count}` files, \
                                     in index order"
                                ));
                            }
                        }
                    }
                    (None, None) => {
                        if r.unpinned {
                            bad("only a templated resource is `$unpinned`".into());
                        }
                    }
                    _ => bad("a templated resource writes both `$index_width` and `$count`".into()),
                }
                if r.format.trim().is_empty() {
                    bad("a resource names its format".into());
                }
                if let Some(sha) = &r.sha256
                    && !is_sha256(sha)
                {
                    bad(format!("`{sha}` is not a lowercase hex SHA-256"));
                }
                if r.sources.is_empty() {
                    bad("a resource names at least one source".into());
                }
                for source in &r.sources {
                    if let Err(why) = check_source(source) {
                        bad(why);
                    }
                }
                let mut files = BTreeSet::from([r.file.as_str()]);
                for shard in &r.shards {
                    if let Err(why) = check_file_path(&shard.file) {
                        bad(format!("the shard `{}`: {why}", shard.file));
                    }
                    if !files.insert(shard.file.as_str()) {
                        bad(format!("the file `{}` is listed twice", shard.file));
                    }
                    match &shard.sha256 {
                        Some(sha256) if is_sha256(sha256) => {}
                        Some(sha256) => bad(format!(
                            "the shard `{}`: `{sha256}` is not a lowercase hex SHA-256",
                            shard.file
                        )),
                        None => bad(format!(
                            "the shard `{}` has no `$sha256`: a catalog's shards are pinned",
                            shard.file
                        )),
                    }
                    if shard.size.is_none() {
                        bad(format!(
                            "the shard `{}` has no `$size`: a catalog's shards are pinned",
                            shard.file
                        ));
                    }
                    for source in &shard.sources {
                        if let Err(why) = check_source(source) {
                            bad(format!("the shard `{}`: {why}", shard.file));
                        }
                    }
                    if r.shard_sources(shard).next().is_none() {
                        bad(format!(
                            "the shard `{}` has no source: the resource's are `$url`s, which \
                             name one file each; give it its own `$sources`, or the resource a \
                             place (`$hub`, `$base_url`, `$local_dir`)",
                            shard.file
                        ));
                    }
                }
            }
            CatalogEntry::TemplateClass(t) => {
                push(&mut errors, described(&t.description));
                let is_root =
                    entry.name().scope().is_none() && entry.name().leaf() == TEMPLATE_CLASS_ROOT;
                if is_root && t.base.is_some() {
                    push::<()>(
                        &mut errors,
                        Err(catalog_error(
                            CatalogRule::Structure,
                            "the template-class root has no base",
                        )),
                    );
                }
                let this = CatalogRef::absolute(entry.name().clone());
                let chain = self.template_chain(from, Some(&this));
                if let Err(e) = &chain {
                    errors.push(e.clone());
                }
                for joined in &t.join {
                    push(&mut errors, self.check_plain_join(from, joined));
                }
                for facet in &t.required_facets {
                    push(
                        &mut errors,
                        self.try_resolve_ref_as(from, facet, "facet", &[EntryKind::Facet]),
                    );
                }
                for (tag, value) in &t.tags {
                    push(&mut errors, self.check_tag_value(from, tag, value));
                }
                if let Some(contract) = &t.contract {
                    push(&mut errors, self.try_contract(contract));
                }
                for (slot, binding) in &t.resources {
                    push(&mut errors, check_segment(slot));
                    if let ResourceBinding::Resource(resource) = binding {
                        push(&mut errors, self.check_dependency_target(from, resource));
                    }
                }
                for slot in t.args.keys() {
                    push(&mut errors, check_segment(slot));
                }
                if let Ok(chain) = chain {
                    let links: Vec<crate::data::catalog::presets::PresetLink<'_>> = chain
                        .iter()
                        .map(|l| crate::data::catalog::presets::PresetLink {
                            owner: l.name,
                            set: &l.class.presets,
                        })
                        .collect();
                    if let Err(found) =
                        crate::data::catalog::presets::ResolvedPresetSet::fold(&links, &|l, a| {
                            self.axis_info(l.owner, a)
                        })
                    {
                        errors.extend(found);
                    }
                }
            }
            CatalogEntry::Build(_) => {}
        }
        errors
    }

    /// A plain join: to a `namespace`. Joining a release
    /// needs a release timestamp, which only a build's membership carries.
    pub(crate) fn check_plain_join(
        &self,
        from: &CatalogName,
        joined: &CatalogRef,
    ) -> BunsenResult<CatalogName> {
        let decl = self.try_resolve_ref_as(
            from,
            joined,
            "group",
            &[EntryKind::Namespace, EntryKind::Release],
        )?;
        if decl.kind() == EntryKind::Release {
            return Err(catalog_error(
                CatalogRule::Release,
                format!(
                    "joins the release group `{}` without a `$released` timestamp; only a build \
                     joins a release, as `{{$group, $released}}`",
                    decl.name()
                ),
            ));
        }
        Ok(decl.name().clone())
    }

    /// Checks a written tag value; returns the tag's full name.
    pub(crate) fn check_tag_value(
        &self,
        from: &CatalogName,
        tag: &CatalogRef,
        value: &serde_json::Value,
    ) -> BunsenResult<CatalogName> {
        let Some(decl) = self.resolve_ref(from, tag) else {
            return Err(catalog_error(
                CatalogRule::Reference,
                format!("no tag `{tag}` is visible from `{from}`; every tag is declared"),
            ));
        };
        let name = decl.name();
        match decl.body() {
            CatalogEntry::Tag(t) => self
                .resolve_type(name, &t.tag_type)
                .map_err(|e| e.problem_message())
                .and_then(|ty| check_value(&ty, value))
                .map(|()| name.clone())
                .map_err(|why| catalog_error(CatalogRule::Tag, format!("the tag `{name}`: {why}"))),
            CatalogEntry::Axis(_) => Err(catalog_error(
                CatalogRule::Tag,
                format!("the tag `{name}` is implied by the axis use; it is never written"),
            )),
            CatalogEntry::Facet(_) => Err(catalog_error(
                CatalogRule::Tag,
                format!("the tag `{name}` is implied by facet membership; it is never written"),
            )),
            _ => Err(catalog_error(
                CatalogRule::Reference,
                format!(
                    "`{tag}` resolves to `{name}`, which is {}, not a tag",
                    with_article(decl.kind().as_str())
                ),
            )),
        }
    }

    /// Resolves a dependency's resource; returns its full name.
    pub(crate) fn check_dependency_target(
        &self,
        from: &CatalogName,
        resource: &CatalogRef,
    ) -> BunsenResult<CatalogName> {
        self.try_resolve_ref_as(from, resource, "resource", &[EntryKind::Resource])
            .map(|d| d.name().clone())
    }

    /// The resource formats the base catalog declares (`$formats`), in the
    /// order written.
    pub fn formats(&self) -> &[FormatEntry] {
        self.layers
            .first()
            .and_then(|l| l.document().formats.as_deref())
            .unwrap_or(&[])
    }

    /// The format `name`, as the base catalog declares it.
    ///
    /// # Errors
    /// [`CatalogRule::Reference`] for a format `$formats` doesn't declare.
    pub fn try_format(
        &self,
        name: &str,
    ) -> BunsenResult<&FormatEntry> {
        self.formats()
            .iter()
            .find(|f| f.name == name)
            .ok_or_else(|| {
                catalog_error(
                    CatalogRule::Reference,
                    format!("no format `{name}`: `$formats` doesn't declare it"),
                )
            })
    }

    /// The Hub mirror set: the origin each build of the `hf-mirror`
    /// contract states
    /// ([`HF_MIRROR_CONTRACT`](crate::data::resources::hub::HF_MIRROR_CONTRACT)),
    /// in the catalog's order, so a layer that declares a mirror adds it after
    /// the ones below it. Read from the builds' declarations, each naming the
    /// contract itself; empty when the catalog has no such contract.
    /// Computed once per state.
    pub fn hub_origins(&self) -> Vec<String> {
        self.hub_origins_memo
            .get_or_init(|| self.scan_hub_origins())
            .clone()
    }

    /// The Hub mirror set ([`hub_origins`](Self::hub_origins)), read from
    /// every build.
    fn scan_hub_origins(&self) -> Vec<String> {
        use crate::data::resources::hub::{
            HF_MIRROR_CATALOG_CONTRACT,
            HF_MIRROR_ORIGIN,
        };
        let mirror = CatalogName::contracts_root().join(
            CatalogRef::parse(HF_MIRROR_CATALOG_CONTRACT)
                .expect("a contract name")
                .path(),
        );
        self.of_kind(EntryKind::Build)
            .iter()
            .filter_map(|entry| {
                let CatalogEntry::Build(build) = entry.body() else {
                    return None;
                };
                let named = self.try_contract(build.contract.as_ref()?).ok()?;
                (named.name() == &mirror)
                    .then(|| {
                        build
                            .args
                            .get(HF_MIRROR_ORIGIN)?
                            .as_str()
                            .map(str::to_string)
                    })
                    .flatten()
            })
            .collect()
    }

    /// The contract `reference` names in `$contracts`
    /// (`qwen3-asr/stated` is `$contracts/qwen3-asr/stated`).
    ///
    /// # Errors
    /// [`CatalogRule::Contract`] when `$contracts` has no such
    /// contract.
    pub fn try_contract(
        &self,
        reference: &CatalogRef,
    ) -> BunsenResult<EntryRef<'_>> {
        let name = CatalogName::contracts_root().join(reference.path());
        match self.declaration(&name) {
            Some(decl) if decl.kind() == EntryKind::Contract => Ok(decl),
            _ => Err(catalog_error(
                CatalogRule::Contract,
                format!("`$contracts` has no contract `{}`", reference.path()),
            )),
        }
    }

    /// The contract `name` and the contracts whose slots it has, the outermost
    /// first: its ancestors, and before them its top-level contract's `$base`
    /// and that contract's lineage. A base that names no contract, or loops,
    /// ends it (the contract's checks say so).
    pub fn contract_lineage(
        &self,
        name: &CatalogName,
    ) -> Vec<(CatalogName, &crate::data::catalog::document::ContractEntry)> {
        let mut lineage = Vec::new();
        let mut at = Some(name.clone());
        while let Some(current) = at {
            if lineage.iter().any(|(n, _)| n == &current) {
                break;
            }
            let Some(CatalogEntry::Contract(c)) = self.declaration(&current).map(|d| d.body())
            else {
                break;
            };
            at = match current.scope() {
                Some(scope) if scope != CatalogName::contracts_root() => Some(scope),
                _ => c
                    .base
                    .as_ref()
                    .and_then(|base| self.try_contract(base).ok())
                    .map(|d| d.name().clone()),
            };
            lineage.push((current, c));
        }
        lineage.reverse();
        lineage
    }

    /// The contracts with `name`'s slots: those nested in it, at any depth,
    /// and those that extend it with `$base`, with their variants.
    pub fn contract_variants(
        &self,
        name: &CatalogName,
    ) -> Vec<CatalogName> {
        self.of_kind(EntryKind::Contract)
            .iter()
            .map(|c| c.name().clone())
            .filter(|c| c != name && self.contract_lineage(c).iter().any(|(n, _)| n == name))
            .collect()
    }

    /// The builds whose contract is `contract` or one of its variants
    /// ([`contract_variants`](Self::contract_variants)).
    pub fn builds_of_contract(
        &self,
        contract: &CatalogName,
    ) -> Vec<CatalogName> {
        self.of_kind(EntryKind::Build)
            .iter()
            .filter(|b| {
                self.resolve_build(b.name()).is_ok_and(|r| {
                    r.contract.as_ref().is_some_and(|c| {
                        self.contract_lineage(c).iter().any(|(n, _)| n == contract)
                    })
                })
            })
            .map(|b| b.name().clone())
            .collect()
    }

    /// A contract's own rules: its slot names, its argument slots' types,
    /// a variant adding slots rather than restating its parents' or its
    /// base's, a `$base` being an abstract contract it doesn't loop through,
    /// and an abstract contract having a variant a build can name.
    fn check_contract(
        &self,
        entry: EntryRef<'_>,
        contract: &crate::data::catalog::document::ContractEntry,
    ) -> Vec<BunsenError> {
        let mut errors = Vec::new();
        let name = entry.name();
        if let Some(base) = &contract.base {
            if name.scope() != Some(CatalogName::contracts_root()) {
                errors.push(catalog_error(
                    CatalogRule::Contract,
                    "only a top-level contract states a `$base`: a variant has its parent's slots",
                ));
            }
            match self.try_contract(base) {
                Ok(decl) => match decl.body() {
                    CatalogEntry::Contract(c) if !c.abstract_ => errors.push(catalog_error(
                        CatalogRule::Contract,
                        format!(
                            "its base `{}` is not abstract: a contract extends an abstract one",
                            base.path()
                        ),
                    )),
                    _ if self
                        .contract_lineage(decl.name())
                        .iter()
                        .any(|(n, _)| n == name) =>
                    {
                        errors.push(catalog_error(
                            CatalogRule::Structure,
                            format!("the `$base` chain loops at `{}`", base.path()),
                        ));
                    }
                    _ => {}
                },
                Err(e) => errors.push(e.context("its `$base`")),
            }
        }
        let lineage = self.contract_lineage(name);
        let inherited: BTreeMap<&String, &CatalogName> = lineage
            .iter()
            .filter(|(n, _)| n != name)
            .flat_map(|(n, c)| c.resources.keys().chain(c.args.keys()).map(move |k| (k, n)))
            .collect();
        for slot in contract.resources.keys().chain(contract.args.keys()) {
            if let Err(e) = check_segment(slot) {
                errors.push(e);
            }
            if let Some(parent) = inherited.get(slot) {
                errors.push(catalog_error(
                    CatalogRule::Contract,
                    format!(
                        "the slot `{slot}` is already its contract `{}`'s: a variant, or a \
                         contract extending a base, only adds slots",
                        parent.contract_path().unwrap_or_default()
                    ),
                ));
            }
        }
        if contract
            .resources
            .keys()
            .any(|k| contract.args.contains_key(k))
        {
            errors.push(catalog_error(
                CatalogRule::Contract,
                "a slot is either a resource or an argument, not both",
            ));
        }
        for (slot, spec) in &contract.resources {
            if spec.formats.iter().any(|f| f.trim().is_empty()) {
                errors.push(catalog_error(
                    CatalogRule::Contract,
                    format!("the resource slot `{slot}` lists an empty format"),
                ));
            }
        }
        for (slot, spec) in &contract.args {
            if let Err(e) = self.resolve_type(name, &spec.type_expr) {
                errors.push(catalog_error(
                    e.rule().unwrap_or(CatalogRule::Structure),
                    format!("the argument slot `{slot}`: {}", e.problem_message()),
                ));
            }
        }
        if contract.abstract_ {
            let concrete = self.contract_variants(name).iter().any(|v| {
                matches!(
                    self.declaration(v).map(|d| d.body()),
                    Some(CatalogEntry::Contract(c)) if !c.abstract_
                )
            });
            if !concrete {
                errors.push(catalog_error(
                    CatalogRule::Contract,
                    "it is abstract, and has no variant a build can name",
                ));
            }
        }
        errors
    }

    /// Resolves an axis use's axis.
    pub(crate) fn axis_info(
        &self,
        from: &CatalogName,
        axis: &CatalogRef,
    ) -> BunsenResult<crate::data::catalog::presets::AxisInfo> {
        let decl = self.try_resolve_ref_as(from, axis, "axis", &[EntryKind::Axis])?;
        let CatalogEntry::Axis(a) = decl.body() else {
            unreachable!("expected an axis")
        };
        Ok(crate::data::catalog::presets::AxisInfo {
            name: decl.name().clone(),
            kind: a.axis,
            members: a.member_names(),
            description: a.description.clone(),
        })
    }

    fn check_join_cycle(
        &self,
        start: EntryRef<'_>,
    ) -> Vec<BunsenError> {
        let mut seen = BTreeSet::new();
        let mut todo = self.direct_groups(start);
        while let Some(name) = todo.pop() {
            if &name == start.name() {
                return vec![catalog_error(
                    CatalogRule::Structure,
                    format!(
                        "`{}` is, through its memberships, a member of itself",
                        start.name()
                    ),
                )];
            }
            if !seen.insert(name.clone()) {
                continue;
            }
            if let Some(d) = self.declaration(&name)
                && d.kind().is_group()
            {
                todo.extend(self.direct_groups(d));
            }
        }
        Vec::new()
    }

    fn check_facet_nesting(
        &self,
        entry: EntryRef<'_>,
    ) -> Vec<BunsenError> {
        let Some(facet) = self.group_facet(entry) else {
            return Vec::new();
        };
        let mut above = self.memberships_of(entry);
        above.remove(entry.name());
        above
            .iter()
            .filter(|g| {
                self.declaration(g)
                    .and_then(|d| self.group_facet(d))
                    .as_ref()
                    == Some(&facet)
            })
            .map(|g| {
                catalog_error(
                    CatalogRule::Facet,
                    format!(
                        "a `{facet}` group can't be within another `{facet}` group, `{g}`: its \
                         members would be in both"
                    ),
                )
            })
            .collect()
    }

    fn check_release_order(
        &self,
        builds: &BTreeSet<CatalogName>,
    ) -> Vec<BunsenError> {
        let mut touched: BTreeSet<CatalogName> = BTreeSet::new();
        for build in builds {
            let Some(entry) = self.declaration(build) else {
                continue;
            };
            if let CatalogEntry::Build(b) = entry.body() {
                for m in &b.join {
                    if let Membership::Release(r) = m
                        && let Some(d) = self.resolve_ref(entry.name(), &r.group)
                    {
                        touched.insert(d.name().clone());
                    }
                }
            }
        }
        let mut errors = Vec::new();
        for group in &touched {
            let Ok(members) = self.releases(group) else {
                continue;
            };
            for (i, (a, ta)) in members.iter().enumerate() {
                for (b, tb) in &members[i + 1..] {
                    if ta.overlaps(tb) {
                        errors.push(
                            catalog_error(
                                CatalogRule::Release,
                                format!(
                                    "`{a}` ({ta}) and `{b}` ({tb}) overlap in `{group}`: pin \
                                     one of them more precisely"
                                ),
                            )
                            .at(group),
                        );
                    }
                }
            }
        }
        errors
    }
}

/// Whether `sha` is a lowercase hex SHA-256.
fn is_sha256(sha: &str) -> bool {
    sha.len() == 64
        && sha
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

/// A resource file's path: `/`-separated segments, none empty, `.` or
/// `..`, with no leading `/` and no `\`.
fn check_file_path(path: &str) -> Result<(), String> {
    let fine = !path.is_empty()
        && !path.contains('\\')
        && path
            .split('/')
            .all(|segment| !segment.is_empty() && segment != "." && segment != "..");
    if fine {
        Ok(())
    } else {
        Err(format!(
            "`{path}` is not a file path: `/`-separated names, none empty, `.` or `..`, and no \
             leading `/`"
        ))
    }
}

/// A source's own fields.
fn check_source(source: &crate::data::catalog::document::ResourceSource) -> Result<(), String> {
    use crate::data::catalog::document::ResourceSource;
    match source {
        ResourceSource::Url(url) | ResourceSource::BaseUrl(url) if url.trim().is_empty() => {
            Err("a URL source is empty".into())
        }
        ResourceSource::LocalDir { name, .. } if name.trim().is_empty() => {
            Err("a `$local_dir` source names no directory".into())
        }
        _ => Ok(()),
    }
}

/// Clears an entry's `merge`: the state holds merged entries.
fn reset_merge(entry: &mut CatalogEntry) {
    match entry {
        CatalogEntry::Namespace(e) => e.merge = MergeMode::Deny,
        CatalogEntry::Contract(e) => e.merge = MergeMode::Deny,
        CatalogEntry::Type(e) => e.merge = MergeMode::Deny,
        CatalogEntry::Release(e) => e.merge = MergeMode::Deny,
        CatalogEntry::Build(e) => e.merge = MergeMode::Deny,
        CatalogEntry::TemplateClass(e) => e.merge = MergeMode::Deny,
        CatalogEntry::Tag(e) => e.merge = MergeMode::Deny,
        CatalogEntry::Axis(e) => e.merge = MergeMode::Deny,
        CatalogEntry::Facet(e) => e.merge = MergeMode::Deny,
        CatalogEntry::Resource(e) => e.merge = MergeMode::Deny,
        CatalogEntry::Alias(e) => e.merge = MergeMode::Deny,
    }
}

/// Applies an `update` occurrence to an entry of the same kind, as its
/// kind defines ([`MergeMode`]).
fn update(
    current: &mut CatalogEntry,
    occurrence: &CatalogEntry,
) -> BunsenResult<()> {
    match (current, occurrence) {
        (CatalogEntry::Namespace(_), CatalogEntry::Namespace(group)) => {
            if group.description.is_some() || !group.join.is_empty() || !group.requires.is_empty() {
                return Err(catalog_error(
                    CatalogRule::Structure,
                    "an extending occurrence carries only its `$kind`, a `$facet` to expect, \
                     and children",
                ));
            }
            Ok(())
        }
        (CatalogEntry::Resource(current), CatalogEntry::Resource(update)) => {
            let differs = update.file != current.file
                || update.format != current.format
                || update.sha256 != current.sha256
                || update.size != current.size
                || update.dtype != current.dtype
                || update.shards != current.shards
                || update.index_width != current.index_width
                || update.count != current.count
                || update.unpinned != current.unpinned
                || update
                    .description
                    .as_ref()
                    .is_some_and(|d| Some(d) != current.description.as_ref());
            if differs {
                return Err(catalog_error(
                    CatalogRule::Merge,
                    "a resource update matches every field but `$sources`; to change the \
                     artifact, replace it",
                ));
            }
            let new: Vec<_> = update
                .sources
                .iter()
                .filter(|s| !current.sources.contains(s))
                .cloned()
                .collect();
            current.sources.splice(0..0, new);
            Ok(())
        }
        (CatalogEntry::Build(_), CatalogEntry::Build(scope)) => {
            let bare = scope.description.is_empty()
                && scope.join.is_empty()
                && scope.template_class.is_none()
                && scope.license.is_none()
                && scope.origin.is_none()
                && scope.tags.is_empty()
                && scope.presets.is_empty()
                && scope.contract.is_none()
                && scope.resources.is_empty()
                && scope.args.is_empty()
                && scope.revisions.is_none();
            if !bare {
                return Err(catalog_error(
                    CatalogRule::Merge,
                    "an extending build occurrence carries only its `$kind` and children: a \
                     build is changed by replacing it",
                ));
            }
            Ok(())
        }
        (CatalogEntry::Alias(current), CatalogEntry::Alias(update)) => {
            current.target = update.target.clone();
            if update.description.is_some() {
                current.description = update.description.clone();
            }
            Ok(())
        }
        (CatalogEntry::Contract(_), _) => Err(catalog_error(
            CatalogRule::Merge,
            "a contract can't be updated: it is the interface its loader is built against; \
             replace it",
        )),
        (other, _) => Err(catalog_error(
            CatalogRule::Merge,
            format!(
                "{} can't be updated; replace it",
                with_article(other.kind().as_str())
            ),
        )),
    }
}

impl CatalogName {
    /// Tags, axes and facets name tags; the contract's implied tag takes one
    /// name from them.
    fn check_not_reserved_tag(&self) -> BunsenResult<()> {
        if *self == crate::data::catalog::resolve::CONTRACT_TAG {
            Err(catalog_error(
                CatalogRule::Conflict,
                format!(
                    "`{self}` is the tag every build's contract implies; nothing else may declare it"
                ),
            ))
        } else {
            Ok(())
        }
    }
}

/// The prefixes that name a bool by its negative.
const NEGATIVE_PREFIXES: [&str; 4] = ["no", "non", "not", "without"];

impl CatalogName {
    /// A bool tag or axis is named by its positive: `timestamps`, not
    /// `no_timestamps`. A bool axis `X` generates its own negative, `no-X`.
    fn check_positive_bool(
        &self,
        what: &str,
    ) -> BunsenResult<()> {
        let leaf = self.leaf().to_ascii_lowercase();
        let negative = NEGATIVE_PREFIXES.iter().find_map(|prefix| {
            leaf.strip_prefix(prefix)
                .and_then(|rest| rest.strip_prefix(['_', '-']))
                .filter(|rest| !rest.is_empty())
        });
        match negative {
            Some(positive) => Err(catalog_error(
                CatalogRule::Name,
                format!(
                    "a bool {what} is named by its positive: `{positive}`, not `{}`",
                    self.leaf()
                ),
            )),
            None => Ok(()),
        }
    }
}

/// `word` with `a` or `an` before it.
pub(crate) fn with_article(word: &str) -> String {
    let an = word
        .chars()
        .next()
        .is_some_and(|c| "aeiou".contains(c.to_ascii_lowercase()));
    format!("{} {word}", if an { "an" } else { "a" })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        data::catalog::{
            document::ResourceSource,
            error::CatalogProblem,
            lookup::LeafMatch,
            testing::fixtures,
        },
        errors::{
            BunsenBlame,
            testing::ErrorMatcher,
        },
    };

    fn n(s: &str) -> CatalogName {
        CatalogName::parse(s).unwrap()
    }

    fn names(refs: Vec<EntryRef<'_>>) -> Vec<String> {
        refs.iter().map(|e| e.name().to_string()).collect()
    }

    /// Pushes `yaml` over the built-in stack, expecting it to be refused,
    /// and checks the stack was left as it was.
    fn refused(yaml: &str) -> BunsenError {
        let mut stack = fixtures::example_stack().unwrap();
        let before = format!("{stack:?}");
        let errors = stack.push_yaml("bad", yaml).unwrap_err();
        assert_eq!(format!("{stack:?}"), before);
        assert!(
            errors
                .problems()
                .iter()
                .all(|p| p.layer.as_deref() == Some("bad"))
        );
        errors
    }

    /// A catalog root called `given`, in any case, is refused.
    #[test]
    fn test_reserved_roots_are_refused() {
        for root in ["given", "Given"] {
            let mut stack = fixtures::example_stack().unwrap();
            let err = stack
                .push_yaml(
                    "local",
                    &format!("{root}: {{ $kind: namespace, $description: A. }}"),
                )
                .unwrap_err();
            assert!(err.has(CatalogRule::Name), "{err}");
            assert!(err.problem_message().contains("is reserved"), "{err}");
        }
    }

    /// The supplemented example stack loads its five layers in order.
    #[test]
    fn test_fixtures_load() {
        let stack = fixtures::supplemented_example_stack().unwrap();
        let labels: Vec<&str> = stack.layers().iter().map(|l| l.label()).collect();
        assert_eq!(
            labels,
            ["prelude", "commons", "qwen3", "whisper", "supplemental"]
        );
    }

    /// A facet's groups are the namespaces that carry it, not the builds in
    /// them; every build is in some family.
    #[test]
    fn test_facet_groups_are_the_groups_not_their_members() {
        let stack = fixtures::example_stack().unwrap();
        assert_eq!(
            names(stack.facet_groups(&n("family"))),
            ["qwen/qwen3", "openai/whisper"]
        );
        assert_eq!(
            names(stack.facet_groups(&n("publisher"))),
            ["qwen", "openai"]
        );
        let in_families = stack.builds_in_facet(&n("family"));
        assert_eq!(in_families.len(), stack.of_kind(EntryKind::Build).len());
    }

    /// A build that joins a family from another publisher's namespace is in
    /// that family and its own publisher, not the family's publisher: a
    /// join doesn't climb the joined group's naming scope.
    #[test]
    fn test_a_join_does_not_climb_the_joined_groups_scope() {
        let mut stack = fixtures::example_stack().unwrap();
        stack
            .push_yaml(
                "acme",
                r#"
acme:
  $kind: namespace
  $facet: publisher
  $description: "Acme."
  tiny:
    $kind: build
    $description: "A Qwen3, by Acme."
    $template_class: /qwen/qwen3/hybrid
    $join: [/qwen/qwen3]
    $resources: { checkpoint: /qwen/qwen3/qwen3-0.6b/checkpoint, config: /qwen/qwen3/qwen3-0.6b/config, tokenizer: /qwen/qwen3/qwen3-0.6b/tokenizer }
    parameters: 600000000
"#,
            )
            .unwrap();
        assert_eq!(
            stack
                .build_memberships(&n("acme/tiny"))
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
            ["acme", "qwen/qwen3"]
        );
        let build = stack.resolve_build(&n("acme/tiny")).unwrap();
        assert_eq!(build.tag("publisher"), Some(&serde_json::json!("acme")));
        assert_eq!(build.tag("family"), Some(&serde_json::json!("qwen/qwen3")));
    }

    /// An entry's occurrences fall through the layers that touch it, the
    /// first its declaration and the rest updates, each in its history.
    #[test]
    fn test_occurrences_fall_through() {
        let stack = fixtures::supplemented_example_stack().unwrap();
        let qwen = n("qwen");
        let found: Vec<(usize, bool)> = stack
            .occurrences(&qwen)
            .map(|e| (e.layer, e.entry.merge() == MergeMode::Update))
            .collect();
        assert_eq!(found, [(1, false), (2, true), (4, true)]);
        let decl = stack.declaration(&qwen).unwrap();
        assert_eq!(decl.declared_in(), 1);
        // Each import that touched it is in its history.
        let history: Vec<(usize, MergeMode)> =
            decl.history().iter().map(|c| (c.layer, c.merge)).collect();
        assert_eq!(
            history,
            [
                (1, MergeMode::Deny),
                (2, MergeMode::Update),
                (4, MergeMode::Update)
            ]
        );
    }

    /// An entry's children are the union of those declared in every layer.
    #[test]
    fn test_children_union() {
        let stack = fixtures::supplemented_example_stack().unwrap();
        let qwen = n("qwen");
        // Children declared in three layers, collected by one walk.
        let kids = names(stack.children(&n("qwen/qwen3")));
        assert!(kids.contains(&"qwen/qwen3/qwen3-0.6b".to_string()));
        assert!(kids.contains(&"qwen/qwen3/qwen3-1.7b".to_string()));
        assert_eq!(names(stack.children(&qwen)), ["qwen/qwen3"]);
    }

    /// The direct children of `name`, by a scan of every declaration: what
    /// the scope index answers.
    fn scanned_children<'a>(
        stack: &'a BunsenCatalogStack,
        name: &CatalogName,
    ) -> Vec<EntryRef<'a>> {
        stack
            .declarations()
            .filter(|e| e.name().scope().as_ref() == Some(name))
            .collect()
    }

    /// Checks `children` answers as a scan does for every declaration, root
    /// and nested, the `$contracts` section and a name nothing declares.
    fn assert_children_as_scanned(stack: &BunsenCatalogStack) {
        let asked = stack
            .declarations()
            .map(|e| e.name().clone())
            .chain([CatalogName::contracts_root(), n("nothing/declared")]);
        for name in asked {
            assert_eq!(
                names(stack.children(&name)),
                names(scanned_children(stack, &name)),
                "{name}"
            );
        }
    }

    /// `children` answers from the scope index as a scan does, in
    /// declaration order; a push takes the index out, so a later catalog's
    /// children are found after the earlier ones, and a refused import
    /// leaves it as it was.
    #[test]
    fn test_children_answer_as_a_scan_does() {
        let mut stack = fixtures::supplemented_example_stack().unwrap();
        assert!(stack.children_memo.get().is_none());
        assert_children_as_scanned(&stack);
        assert!(!stack.children(&CatalogName::contracts_root()).is_empty());
        let whisper = n("openai/whisper");
        let before = names(stack.children(&whisper));
        stack
            .push_yaml(
                "more",
                r#"
fine:
  $kind: namespace
  $description: "Fine."
  inner: { $kind: namespace, $description: "Inner." }
openai:
  $kind: namespace
  $merge: update
  whisper:
    $kind: namespace
    $merge: update
    extra: { $kind: namespace, $description: "Extra." }
"#,
            )
            .unwrap();
        assert!(stack.children_memo.get().is_none());
        assert_children_as_scanned(&stack);
        let mut expected = before;
        expected.push("openai/whisper/extra".to_string());
        assert_eq!(names(stack.children(&whisper)), expected);
        assert_eq!(names(stack.children(&n("fine"))), ["fine/inner"]);
        let index = stack.children_memo.get().cloned().unwrap();
        // Refused as it is applied (a conflict), and by its validation
        // (the replacement drops the facet), each adding a child first.
        let refusals = [
            (
                "conflict",
                r#"
fine:
  $kind: namespace
  $merge: update
  more: { $kind: namespace, $description: "More." }
qwen: { $kind: namespace, $description: "Again." }
"#,
                CatalogRule::Conflict,
            ),
            (
                "validation",
                r#"
fine:
  $kind: namespace
  $merge: update
  more: { $kind: namespace, $description: "More." }
qwen: { $kind: namespace, $merge: replace, $description: "No facet." }
"#,
                CatalogRule::Facet,
            ),
        ];
        for (label, yaml, rule) in refusals {
            let errors = stack.push_yaml(label, yaml).unwrap_err();
            assert!(errors.has(rule), "{label}: {errors}");
            assert_eq!(stack.children_memo.get(), Some(&index), "{label}");
            assert_children_as_scanned(&stack);
            assert_eq!(names(stack.children(&n("fine"))), ["fine/inner"]);
        }
    }

    /// A contract's builds come through their template classes, a group's
    /// members through placement and joins, and a release group placed in a
    /// family puts its members there too.
    #[test]
    fn test_members_come_through_groups_and_template_classes() {
        let stack = fixtures::example_stack().unwrap();
        // Through the class chain: the class names the contract.
        let qwen3 = stack.builds_of_contract(&n("$contracts/qwen3-lm"));
        assert_eq!(qwen3.len(), 3, "{qwen3:?}");
        let family = stack.members_of(&n("qwen/qwen3"));
        assert_eq!(family.len(), 3, "{family:?}");
        let refresh = stack.members_of(&n("qwen/qwen3/qwen3-2507"));
        assert_eq!(refresh, [n("qwen/qwen3/qwen3-4b-thinking-2507")]);
        // The release group is placed in its family, so its members are too.
        assert!(
            stack
                .build_memberships(&n("openai/whisper/large/large-v1"))
                .contains(&n("openai/whisper/large/release"))
        );
    }

    /// A release group's builds order by release time, the latest last; asking
    /// a namespace for its releases is a `Constraint` refusal, blamed on the
    /// user.
    #[test]
    fn test_releases_order_by_time() {
        let stack = fixtures::example_stack().unwrap();
        let group = n("openai/whisper/large/release");
        let order: Vec<String> = stack
            .releases(&group)
            .unwrap()
            .iter()
            .map(|(b, t)| format!("{} {t}", b.leaf()))
            .collect();
        assert_eq!(
            order,
            [
                "large-v1 2022-09",
                "large-v2 2022-12",
                "large-v3 2023-11-06"
            ]
        );
        assert_eq!(
            stack.latest(&group).unwrap(),
            Some(n("openai/whisper/large/large-v3"))
        );
        ErrorMatcher::constraint()
            .blame(BunsenBlame::User)
            .message_eq("`openai/whisper` is a namespace, not a release group (reference)")
            .has_cause::<CatalogProblem>()
            .assert_err(&stack.releases(&n("openai/whisper")));
    }

    /// Declaring an entry again, or a child name already taken in its scope by
    /// another layer, breaks the `Conflict` rule.
    #[test]
    fn test_redeclaring_is_a_conflict() {
        let errors = refused("qwen: { $kind: namespace, $description: \"Again.\" }\n");
        assert!(errors.has(CatalogRule::Conflict), "{errors}");
        assert!(errors.mentions("already declared in `commons`"));

        // A child name already taken in the scope, from another layer.
        let errors = refused(
            r#"
qwen:
  $kind: namespace
  $merge: update
  qwen3:
    $kind: namespace
    $merge: update
    qwen3-0.6b: { $kind: namespace, $description: "Collides with a build." }
"#,
        );
        assert!(errors.has(CatalogRule::Conflict), "{errors}");
    }

    /// An update must extend an entry an earlier catalog or this one declares,
    /// keep its kind and facet, and carry only its `$kind`.
    #[test]
    fn test_extensions_must_match_their_declarations() {
        let undeclared = refused("mistral: { $kind: namespace, $merge: update }\n");
        assert!(
            undeclared.mentions("no earlier catalog or this one declares"),
            "{undeclared}"
        );

        let wrong_facet = refused("qwen: { $kind: namespace, $merge: update, $facet: family }\n");
        assert!(wrong_facet.has(CatalogRule::Merge), "{wrong_facet}");
        assert!(wrong_facet.mentions("declared with `publisher`"));

        let wrong_kind =
            refused("qwen: { $kind: release, $merge: update, $description: \"R.\" }\n");
        assert!(
            wrong_kind.mentions("it is declared a namespace"),
            "{wrong_kind}"
        );

        let carries =
            refused("qwen: { $kind: namespace, $merge: update, $description: \"No.\" }\n");
        assert!(carries.mentions("carries only its `$kind`"), "{carries}");
    }

    /// A facet group may not nest in another of the same facet, and a build
    /// must be in exactly one group of each facet.
    #[test]
    fn test_facet_rules() {
        let nested = refused(
            "qwen:\n  $kind: namespace\n  $merge: update\n  qwen3:\n    $kind: namespace\n    $merge: update\n    sub: { $kind: namespace, $facet: family, $description: \"D.\" }\n",
        );
        assert!(
            nested.mentions("can't be within another `family` group"),
            "{nested}"
        );

        let two = refused(
            r#"
qwen:
  $kind: namespace
  $merge: update
  qwen3:
    $kind: namespace
    $merge: update
    both-families:
      $kind: build
      $description: "In two families."
      $join: [openai/whisper]
      parameters: 1
"#,
        );
        assert!(two.mentions("more than one `family` group"), "{two}");

        let none = refused(
            r#"
loose:
  $kind: namespace
  $description: "No facet."
  orphan: { $kind: build, $description: "In no family." }
"#,
        );
        assert!(none.mentions("in no `family` group"), "{none}");
        assert!(none.mentions("in no `publisher` group"), "{none}");
    }

    /// A later catalog may reuse a leaf above, below, or beside an existing
    /// one, so long as no earlier reference changes; a lookup then needs a
    /// spelling only one entry matches.
    #[test]
    fn test_names_repeat_in_other_scopes() {
        // A name is unique in its scope only: a later catalog may reuse a
        // leaf above, below or beside an existing one, so long as no
        // earlier reference changes.
        let mut stack = fixtures::example_stack().unwrap();
        stack
            .push_yaml(
                "reuse",
                r#"
timestamps: { $kind: namespace, $description: "Above openai/whisper/timestamps." }
qwen:
  $kind: namespace
  $merge: update
  qwen3:
    $kind: namespace
    $merge: update
    qwen3-0.6b-extras:
      $kind: namespace
      $description: "Beside the family's class."
      hybrid: { $kind: template_class, $description: "A namesake." }
"#,
            )
            .unwrap();
        // Earlier references still resolve where they did.
        let b = stack.resolve_build(&n("qwen/qwen3/qwen3-0.6b")).unwrap();
        assert_eq!(b.template_chain[1], n("qwen/qwen3/hybrid"));
        // A lookup takes the least unique spelling: a full name, or a
        // partial one that only one entry matches.
        let classes = [EntryKind::TemplateClass];
        assert_eq!(
            stack
                .find("qwen/qwen3/hybrid", &classes, LeafMatch::Exact)
                .unwrap(),
            n("qwen/qwen3/hybrid")
        );
        assert_eq!(
            stack
                .find("qwen3-0.6b-extras/hybrid", &classes, LeafMatch::Exact)
                .unwrap(),
            n("qwen/qwen3/qwen3-0.6b-extras/hybrid")
        );
        let both = stack
            .find("hybrid", &classes, LeafMatch::Exact)
            .unwrap_err();
        assert!(both.problem_message().contains("is ambiguous"), "{both}");
        assert_eq!(
            stack.display_name(&n("timestamps")).short,
            "timestamps",
            "the root's is its full name"
        );
    }

    /// A later catalog replaces a namespace, taking its description, and
    /// updates a resource, adding its sources.
    #[test]
    fn test_a_later_catalog_updates_and_replaces() {
        // One catalog states a name once; a later one updates or replaces it.
        let mut stack = fixtures::example_stack().unwrap();
        stack
            .push_yaml(
                "first",
                r#"
local:
  $kind: namespace
  $description: "First."
  notes: { $kind: resource, $file: notes.txt, $format: text, $sources: [{ $url: "https://a/notes.txt" }] }
"#,
            )
            .unwrap();
        stack
            .push_yaml(
                "second",
                r#"
local:
  $kind: namespace
  $merge: replace
  $description: "Second."
  notes:
    $kind: resource
    $merge: update
    $file: notes.txt
    $format: text
    $sources: [{ $url: "https://b/notes.txt" }]
"#,
            )
            .unwrap();
        let local = stack.declaration(&n("local")).unwrap();
        assert_eq!(
            local.group().unwrap().description.as_deref(),
            Some("Second.")
        );
        let notes = stack.resource(&n("local/notes")).unwrap();
        assert_eq!(notes.sources.len(), 2);
    }

    /// A refused import adds nothing, not even its entries that were fine.
    #[test]
    fn test_a_refused_import_leaves_the_state_as_it_was() {
        let mut stack = fixtures::example_stack().unwrap();
        let before: Vec<String> = stack.declarations().map(|e| e.name().to_string()).collect();
        let errors = stack
            .push_yaml(
                "half-good",
                r#"
fine: { $kind: namespace, $description: "Would be fine on its own." }
qwen: { $kind: namespace, $description: "A conflict." }
"#,
            )
            .unwrap_err();
        assert!(errors.has(CatalogRule::Conflict));
        let after: Vec<String> = stack.declarations().map(|e| e.name().to_string()).collect();
        assert_eq!(before, after);
        assert!(stack.declaration(&n("fine")).is_none());
    }

    /// A refused import is undone wherever it is refused: before it is
    /// applied, by a conflict as it is applied, by a capture, and by its
    /// validation. The stack is as it was, every field (its `Debug` form),
    /// the memos the state had computed too, and takes a later import as
    /// the stack that never saw the refused one does.
    #[test]
    fn test_a_refused_import_is_undone_at_each_failure_point() {
        let mut stack = fixtures::example_stack().unwrap();
        stack.hub_origins();
        stack.aliases_by_target();
        stack.children(&n("openai/whisper"));
        assert!(stack.hub_origins_memo.get().is_some());
        assert!(stack.aliases_memo.get().is_some());
        assert!(stack.children_memo.get().is_some());
        let untouched = stack.clone();
        let before = format!("{stack:?}");
        // Changes fine on their own: a declaration, namespace updates with a
        // new child, and a resource update (its new sources first). Each
        // case adds what refuses it.
        let changes = r#"
fine: { $kind: namespace, $description: "Would be fine on its own." }
openai:
  $kind: namespace
  $merge: update
  whisper:
    $kind: namespace
    $merge: update
    extra: { $kind: namespace, $description: "Would be fine on its own." }
    vocabulary:
      $kind: resource
      $merge: update
      $file: multilingual.tiktoken
      $format: tiktoken
      $sha256: "2000000000000000000000000000000000000000000000000000000000000001"
      $sources: [{ $url: "https://mirror.example/multilingual.tiktoken" }]
"#;
        let cases = [
            // Refused before it is applied: names differing in case.
            (
                "case",
                format!("{changes}QWEN: {{ $kind: namespace, $description: \"Q.\" }}\n"),
                CatalogRule::Conflict,
            ),
            // Refused as it is applied: a name declared again.
            (
                "conflict",
                format!(
                    "{changes}qwen: {{ $kind: namespace, $merge: replace, $facet: publisher, \
                     $description: \"Replaced.\" }}\nfamily: {{ $kind: facet, $description: \
                     \"Again.\" }}\n"
                ),
                CatalogRule::Conflict,
            ),
            // Refused by a capture: a tag nearer to an earlier reference.
            (
                "capture",
                format!(
                    "{changes}qwen:\n  $kind: namespace\n  $merge: update\n  qwen3:\n    \
                     $kind: namespace\n    $merge: update\n    parameters: {{ $kind: tag, \
                     $type: $count, $description: \"Nearer.\" }}\n"
                ),
                CatalogRule::Conflict,
            ),
            // Refused by its validation: the replacement drops the facet,
            // and the validation resolves every build, computing the memos
            // over the changed state.
            (
                "validation",
                format!(
                    "{changes}qwen: {{ $kind: namespace, $merge: replace, $description: \"No \
                     facet.\" }}\n"
                ),
                CatalogRule::Facet,
            ),
        ];
        for (label, yaml, rule) in &cases {
            let errors = stack.push_yaml(*label, yaml).unwrap_err();
            assert!(errors.has(*rule), "{label}: {errors}");
            assert_eq!(format!("{stack:?}"), before, "{label}");
        }
        let later = r#"
fine: { $kind: namespace, $description: "Fine." }
openai:
  $kind: namespace
  $merge: update
  whisper:
    $kind: namespace
    $merge: update
    extra: { $kind: namespace, $description: "Fine." }
"#;
        let mut fresh = untouched;
        stack.push_yaml("later", later).unwrap();
        fresh.push_yaml("later", later).unwrap();
        assert_eq!(format!("{stack:?}"), format!("{fresh:?}"));
    }

    /// A replacing entry takes the original's place for every reference, below
    /// it too, keeps its declaration's layer, and leaves its children
    /// untouched.
    #[test]
    fn test_replace_substitutes_for_every_reference() {
        let mut stack = fixtures::supplemented_example_stack().unwrap();
        stack
            .push_yaml(
                "rename",
                r#"
qwen: { $kind: namespace, $merge: replace, $facet: publisher, $description: "Qwen, renamed." }
"#,
            )
            .unwrap();
        let qwen = stack.declaration(&n("qwen")).unwrap();
        assert_eq!(
            qwen.history().last().map(|c| (c.layer, c.merge)),
            Some((5, MergeMode::Replace))
        );
        assert_eq!(qwen.declared_in(), 1);
        assert_eq!(
            qwen.group().unwrap().description.as_deref(),
            Some("Qwen, renamed.")
        );
        // Builds in catalogs below it see the replacement.
        let b = stack.resolve_build(&n("qwen/qwen3/qwen3-0.6b")).unwrap();
        assert_eq!(b.facets[&n("publisher")], n("qwen"));
        // Its children are entries of their own, untouched.
        assert_eq!(stack.children(&n("qwen")).len(), 1);
    }

    /// A replacement that takes builds out of their facet group, changes the
    /// kind, or replaces nothing is refused.
    #[test]
    fn test_a_replacement_that_breaks_builds_is_refused() {
        // Dropping the facet takes every Qwen build out of its publisher.
        let errors =
            refused("qwen: { $kind: namespace, $merge: replace, $description: \"No facet.\" }\n");
        assert!(errors.mentions("in no `publisher` group"), "{errors}");
        let kind = refused("qwen: { $kind: release, $merge: replace, $description: \"R.\" }\n");
        assert!(kind.mentions("a replacement keeps the kind"), "{kind}");
        let missing = refused("country: { $kind: facet, $merge: replace, $description: \"C.\" }\n");
        assert!(
            missing.mentions("replaces `country`, which no earlier catalog or this one declares"),
            "{missing}"
        );
    }

    /// A resource update matching every field but its sources puts its new
    /// sources first.
    #[test]
    fn test_a_resource_update_puts_its_sources_first() {
        // A resource update matches every field but its sources, and puts
        // its new sources first.
        let mut stack = fixtures::example_stack().unwrap();
        stack
            .push_yaml(
                "mirror",
                r#"
openai:
  $kind: namespace
  $merge: update
  whisper:
    $kind: namespace
    $merge: update
    vocabulary:
      $kind: resource
      $merge: update
      $file: multilingual.tiktoken
      $format: tiktoken
      $sha256: "2000000000000000000000000000000000000000000000000000000000000001"
      $sources: [{ $url: "https://mirror.example/multilingual.tiktoken" }]
"#,
            )
            .unwrap();
        let v1 = stack
            .resolve_build(&n("openai/whisper/large/large-v1"))
            .unwrap();
        let sources = &v1.resources["vocabulary"].entry.sources;
        assert_eq!(sources.len(), 2);
        assert_eq!(
            sources[0],
            ResourceSource::Url("https://mirror.example/multilingual.tiktoken".into())
        );
    }

    /// A resource update that changes a field other than its sources is
    /// refused.
    #[test]
    fn test_a_resource_update_matches_every_field_but_sources() {
        let changed = refused(
            r#"
openai:
  $kind: namespace
  $merge: update
  whisper:
    $kind: namespace
    $merge: update
    vocabulary:
      $kind: resource
      $merge: update
      $file: other.tiktoken
      $format: tiktoken
      $sources: [{ $url: "https://mirror.example/other.tiktoken" }]
"#,
        );
        assert!(
            changed.mentions("matches every field but `$sources`"),
            "{changed}"
        );
    }

    /// Contracts are the base catalog's alone: a later catalog cannot write
    /// `$contracts`, so a contract never meets an update.
    #[test]
    fn test_a_contract_meets_no_update() {
        let contract = refused(
            "$contracts:\n  qwen3-lm: { $kind: contract, $merge: update, $description: \"C.\" }\n",
        );
        assert!(
            contract.mentions("only the base catalog declares `$contracts`"),
            "{contract}"
        );
    }

    /// An extending build occurrence carries only its `$kind`: a build is
    /// not updated.
    #[test]
    fn test_an_extending_build_carries_only_its_kind() {
        let build = refused(
            "qwen:\n  $kind: namespace\n  $merge: update\n  qwen3:\n    $kind: namespace\n    $merge: update\n    qwen3-0.6b: { $kind: build, $merge: update, $description: \"B.\" }\n",
        );
        assert!(
            build.mentions("an extending build occurrence carries only its `$kind`"),
            "{build}"
        );
    }

    /// A bare build occurrence is a scope: through it, an update reaches a
    /// resource the build declares, and leaves the build unchanged.
    #[test]
    fn test_an_update_reaches_through_a_bare_build() {
        let mut stack = fixtures::example_stack().unwrap();
        stack
            .push_yaml(
                "local",
                r#"
openai:
  $kind: namespace
  $merge: update
  whisper:
    $kind: namespace
    $merge: update
    large:
      $kind: namespace
      $merge: update
      large-v2:
        $kind: build
        $merge: update
        checkpoint:
          $kind: resource
          $merge: update
          $file: large-v2.pt
          $format: pytorch
          $dtype: float16
          $sha256: "3000000000000000000000000000000000000000000000000000000000000002"
          $sources: [{ $local_dir: { $name: shipped, $default: ["/opt/whisper"] } }]
"#,
            )
            .unwrap();
        let v2 = stack
            .resolve_build(&n("openai/whisper/large/large-v2"))
            .unwrap();
        let sources = &v2.resources["checkpoint"].entry.sources;
        assert_eq!(sources.len(), 2);
        assert!(
            matches!(
                &sources[0],
                ResourceSource::LocalDir { name, .. } if name == "shipped"
            ),
            "{sources:?}"
        );
        assert_eq!(
            v2.description, "Whisper large-v2.",
            "the build is unchanged"
        );
    }

    /// A namespace update changes no entry, so its catalog's validation
    /// resolves only the builds the catalog declares; a replacement, or an
    /// update of a build (and so of its resources), resolves every build
    /// again, and finds the earlier builds a replacement breaks.
    #[test]
    fn test_a_namespace_update_resolves_only_the_builds_it_declares() {
        // After a push, the top catalog is the one pushed and the state is
        // the one its validation saw, so `builds_to_validate` names the
        // builds that validation resolved.
        let mut stack = fixtures::example_stack().unwrap();
        let every_build = |stack: &BunsenCatalogStack| -> BTreeSet<CatalogName> {
            stack
                .of_kind(EntryKind::Build)
                .iter()
                .map(|b| b.name().clone())
                .collect()
        };

        // Namespace updates that only add children: the new build alone.
        stack
            .push_yaml(
                "extend",
                r#"
qwen:
  $kind: namespace
  $merge: update
  qwen3:
    $kind: namespace
    $merge: update
    $facet: family
    qwen3-0.6b-again:
      $kind: build
      $description: "Qwen3-0.6B, declared again under another name."
      $license: Apache-2.0
      $template_class: hybrid
      $resources: { checkpoint: qwen3-0.6b/checkpoint, config: qwen3-0.6b/config, tokenizer: qwen3-0.6b/tokenizer }
      parameters: 600000000
"#,
            )
            .unwrap();
        assert_eq!(
            stack.builds_to_validate(),
            BTreeSet::from([n("qwen/qwen3/qwen3-0.6b-again")])
        );
        assert!(stack.builds_to_validate().len() < every_build(&stack).len());
        stack
            .resolve_build(&n("qwen/qwen3/qwen3-0.6b-again"))
            .unwrap();

        // An update of a build (to update one of its resources): every
        // build.
        stack
            .push_yaml(
                "sources",
                r#"
qwen:
  $kind: namespace
  $merge: update
  qwen3:
    $kind: namespace
    $merge: update
    qwen3-0.6b:
      $kind: build
      $merge: update
      config:
        $kind: resource
        $merge: update
        $file: config.json
        $format: json
        $sha256: "1000000000000000000000000000000000000000000000000000000000000002"
        $sources: [{ $url: "https://mirror.example/qwen3-0.6b/config.json" }]
"#,
            )
            .unwrap();
        assert_eq!(stack.builds_to_validate(), every_build(&stack));

        // A replacement: every build, and the earlier builds it breaks are
        // found. Replacing the family without its `$facet` leaves its
        // builds in no `family` group.
        let before = stack.layers().len();
        let errors = stack
            .push_yaml(
                "no-family",
                r#"
qwen:
  $kind: namespace
  $merge: update
  qwen3:
    $kind: namespace
    $merge: replace
    $description: "Qwen3, in no family."
    $requires: [parameters]
"#,
            )
            .unwrap_err();
        assert_eq!(stack.layers().len(), before);
        assert!(errors.mentions("in no `family` group"), "{errors}");
        let at: BTreeSet<&str> = errors
            .problems()
            .iter()
            .filter_map(|p| p.entry.as_deref())
            .collect();
        assert!(at.contains("qwen/qwen3/qwen3-0.6b"), "{errors}");
        assert!(at.contains("qwen/qwen3/qwen3-0.6b-again"), "{errors}");
    }

    /// A templated resource is a numbered set of files: its `$shards`, when
    /// listed, are its files in index order, and its own pins are refused.
    #[test]
    fn test_templated_resources() {
        let shard = |i: usize, digit: char| {
            format!(
                "{{ $file: shard_{i:02}.parquet, $sha256: \"{}\", $size: 9 }}",
                digit.to_string().repeat(64)
            )
        };
        let set = |extra: &str, shards: &str| {
            format!(
                r#"
data:
  $kind: namespace
  $description: "Data."
  set:
    $kind: resource
    $file: "shard_{{index}}.parquet"
    $format: parquet
    $index_width: 2
    $count: 2
    $sources: [{{ $hub: {{ $repo: o/set, $revision: abc, $dataset: true }} }}]
    {extra}
    {shards}
"#
            )
        };
        let mut stack = fixtures::example_stack().unwrap();
        stack
            .push_yaml(
                "pinned",
                &set(
                    "",
                    &format!("$shards: [{}, {}]", shard(0, 'a'), shard(1, 'b')),
                ),
            )
            .unwrap();
        let mut stack2 = fixtures::example_stack().unwrap();
        stack2
            .push_yaml("loose", &set("$unpinned: true", ""))
            .unwrap();

        for (bad, why) in [
            (
                set(
                    "",
                    &format!("$shards: [{}, {}]", shard(1, 'a'), shard(0, 'b')),
                ),
                "its `2` files, in index order",
            ),
            (
                set(
                    "$unpinned: true",
                    &format!("$shards: [{}, {}]", shard(0, 'a'), shard(1, 'b')),
                ),
                "lists no `$shards`",
            ),
            (set("$sha256: \"cc\"", ""), "pins its files in `$shards`"),
            (
                set("", "").replace("$count: 2", ""),
                "both `$index_width` and `$count`",
            ),
            (set("", "").replace("{index}", "all"), "exactly once"),
        ] {
            let err = refused(&bad);
            assert!(err.mentions(why), "{why}: {err}");
        }
    }

    /// The example stack with a `local` namespace over it: a sharded
    /// resource, its index pinned at an exact URL with a base URL beside it,
    /// one shard with a source of its own; and a resource at a nested path.
    fn files_stack() -> BunsenCatalogStack {
        let mut stack = fixtures::example_stack().unwrap();
        stack
            .push_yaml(
                "files",
                r#"
local:
  $kind: namespace
  $description: "Local files."
  sharded:
    $kind: resource
    $file: model.safetensors.index.json
    $format: safetensors-index
    $sha256: "5000000000000000000000000000000000000000000000000000000000000001"
    $size: 27000
    $sources:
      - { $url: "https://exact.example/model.safetensors.index.json" }
      - { $base_url: "https://mirror.example/repo" }
    $shards:
      - { $file: model-00001-of-00002.safetensors, $sha256: "5000000000000000000000000000000000000000000000000000000000000002", $size: 4000000000 }
      - $file: model-00002-of-00002.safetensors
        $sha256: "5000000000000000000000000000000000000000000000000000000000000003"
        $size: 3000000000
        $sources: [{ $url: "https://exact.example/model-00002-of-00002.safetensors" }]
  nested:
    $kind: resource
    $file: encoder/config.json
    $format: json
    $sources: [{ $local_dir: { $name: other-tool, $default: ["~/.cache/other-tool"] } }]
"#,
            )
            .unwrap();
        stack
    }

    /// A shard has its own sources first, then the resource's places; the
    /// index's exact `$url` is the index's alone.
    #[test]
    fn test_a_shard_takes_its_own_sources_then_the_places() {
        let stack = files_stack();
        let sharded = stack.resource(&n("local/sharded")).unwrap();
        // A shard has its own sources first, then the resource's places: the
        // index's exact `$url` is the index's alone.
        let second: Vec<String> = sharded
            .shard_sources(&sharded.shards[1])
            .map(ToString::to_string)
            .collect();
        assert_eq!(
            second,
            [
                "https://exact.example/model-00002-of-00002.safetensors",
                "https://mirror.example/repo/*"
            ]
        );
        assert_eq!(sharded.shard_sources(&sharded.shards[0]).count(), 1);
        assert_eq!(sharded.size, Some(27000));
    }

    /// A shard needs a source, a pin, and a size (a catalog's shards are
    /// pinned, whatever a build at a revision unpins); a resource's path
    /// stays relative.
    #[test]
    fn test_bad_shards_are_refused() {
        // A shard needs a source, a pin and a size; a path stays relative.
        let only_urls = refused(
            r#"
bad-shards:
  $kind: resource
  $file: index.json
  $format: safetensors-index
  $sources: [{ $url: "https://x/index.json" }]
  $shards: [{ $file: a.safetensors, $sha256: "5000000000000000000000000000000000000000000000000000000000000004", $size: 1 }]
"#,
        );
        assert!(
            only_urls.mentions("the shard `a.safetensors` has no source"),
            "{only_urls}"
        );
        let pinless = refused(
            "p: { $kind: resource, $file: i.json, $format: f, $sources: [{ $base_url: \"https://x\" }], $shards: [{ $file: a, $sha256: nope, $size: 1 }] }\n",
        );
        assert!(
            pinless.mentions("the shard `a`: `nope` is not a lowercase hex SHA-256"),
            "{pinless}"
        );
        let sizeless = refused(
            "p: { $kind: resource, $file: i.json, $format: f, $sources: [{ $base_url: \"https://x\" }], $shards: [{ $file: a, $sha256: \"5000000000000000000000000000000000000000000000000000000000000004\" }] }\n",
        );
        assert!(
            sizeless.mentions("the shard `a` has no `$size`: a catalog's shards are pinned"),
            "{sizeless}"
        );
        let unpinned = refused(
            "p: { $kind: resource, $file: i.json, $format: f, $sources: [{ $base_url: \"https://x\" }], $shards: [{ $file: a, $size: 1 }] }\n",
        );
        assert!(
            unpinned.mentions("the shard `a` has no `$sha256`: a catalog's shards are pinned"),
            "{unpinned}"
        );
        let rooted = refused(
            "p: { $kind: resource, $file: /etc/passwd, $format: f, $sources: [{ $url: \"https://x\" }] }\n",
        );
        assert!(
            rooted.mentions("`/etc/passwd` is not a file path"),
            "{rooted}"
        );
    }

    /// An update of a sharded resource adds sources, and nothing else.
    #[test]
    fn test_a_sharded_update_adds_only_sources() {
        let stack = files_stack();
        // An update adds sources, and nothing else.
        let reshard = stack
            .clone()
            .push_yaml(
                "reshard",
                r#"
local:
  $kind: namespace
  $merge: update
  sharded:
    $kind: resource
    $merge: update
    $file: model.safetensors.index.json
    $format: safetensors-index
    $sha256: "5000000000000000000000000000000000000000000000000000000000000001"
    $size: 27000
    $sources: [{ $base_url: "https://other.example/repo" }]
"#,
            )
            .unwrap_err();
        assert!(
            reshard.mentions("matches every field but `$sources`"),
            "{reshard}"
        );
    }

    /// A lookup matches names ignoring case, in every segment.
    #[test]
    fn test_names_are_looked_up_ignoring_case() {
        let stack = fixtures::example_stack().unwrap();
        let v3 = n("openai/whisper/large/large-v3");
        assert_eq!(stack.find_build("Large-V3").unwrap(), v3);
        assert_eq!(
            stack.find_build("OpenAI/Whisper/Large/Large-V3").unwrap(),
            v3
        );
    }

    /// A catalog may not write a name in another case than the stack, or
    /// than itself, writes it; a distinct name that only looks alike passes.
    #[test]
    fn test_names_are_cased_consistently() {
        // A catalog may not write a name in another case than the stack, or
        // than itself, writes it.
        let across = refused(
            "OpenAI:\n  $kind: namespace\n  $merge: update\n  extra: { $kind: namespace, $description: \"E.\" }\n",
        );
        assert!(
            across.mentions("`OpenAI` and `openai` differ only in case"),
            "{across}"
        );
        let within = refused(
            r#"
local: { $kind: namespace, $description: "L." }
LOCAL-2: { $kind: namespace, $description: "Fine: another name." }
Local:
  $kind: namespace
  $merge: update
  extra: { $kind: namespace, $description: "E." }
"#,
        );
        assert!(
            within.mentions("`Local` and `local` differ only in case"),
            "{within}"
        );
        assert!(!within.mentions("LOCAL-2"), "{within}");
    }

    /// A build's own resource is its own, the family's is found by
    /// climbing, and the class' resolves at the class; the release group is
    /// found the same way.
    #[test]
    fn test_references_resolve_from_where_they_are_written() {
        let stack = fixtures::example_stack().unwrap();
        // A build's `checkpoint` is its own; the family's `vocabulary` is
        // found by climbing; the class's `vocabulary` resolves at the class.
        let v1 = stack
            .resolve_build(&n("openai/whisper/large/large-v1"))
            .unwrap();
        assert_eq!(
            v1.resources["checkpoint"].resource,
            n("openai/whisper/large/large-v1/checkpoint")
        );
        assert_eq!(
            v1.resources["vocabulary"].resource,
            n("openai/whisper/vocabulary")
        );
        assert_eq!(
            v1.resources["vocabulary"].set_by,
            n("openai/whisper/multilingual")
        );
        assert_eq!(v1.release.unwrap().group, n("openai/whisper/large/release"));
    }

    /// A reference with a leading `/` resolves from the root only.
    #[test]
    fn test_a_rooted_reference_resolves_from_the_root_only() {
        // A leading `/` resolves from the root only.
        let errors = refused(
            r#"
openai:
  $kind: namespace
  $merge: update
  whisper:
    $kind: namespace
    $merge: update
    large:
      $kind: namespace
      $merge: update
      rooted:
        $kind: build
        $description: "Asks for a root `release`."
        $template_class: multilingual
        $join: [{ $group: /release, $released: "2030" }]
        $resources: { checkpoint: large-v1/checkpoint }
        parameters: 1
"#,
        );
        assert!(
            errors.mentions("no release group `/release` is visible"),
            "{errors}"
        );
    }

    /// The nearest name is taken whatever its kind; a wrong kind is an
    /// error, not a reason to keep climbing.
    #[test]
    fn test_the_nearest_name_is_taken_whatever_its_kind() {
        let errors = refused(
            r#"
openai:
  $kind: namespace
  $merge: update
  whisper:
    $kind: namespace
    $merge: update
    large:
      $kind: namespace
      $merge: update
      wrong-kind:
        $kind: build
        $description: "Its `vocabulary` dependency names a group."
        $template_class: multilingual
        $resources: { checkpoint: large-v1/checkpoint, vocabulary: release }
        parameters: 1
"#,
        );
        assert!(
            errors.mentions(
                "`release` resolves to `openai/whisper/large/release`, which is a release"
            ),
            "{errors}"
        );
    }

    /// The example stack with two aliases over it: `large`, at the root, to
    /// `large-v3`, and `openai/whisper/turbo`, to `large-v3-turbo`.
    fn aliased_stack() -> BunsenCatalogStack {
        let mut stack = fixtures::example_stack().unwrap();
        stack
            .push_yaml(
                "aliases",
                r#"
large:
  $kind: alias
  $description: "The newest large Whisper."
  $ref: { $path: openai/whisper/large/large-v3, $kind: build }
openai:
  $kind: namespace
  $merge: update
  whisper:
    $kind: namespace
    $merge: update
    turbo: { $kind: alias, $ref: { $path: large/large-v3-turbo, $kind: build } }
"#,
            )
            .unwrap();
        stack
    }

    /// A lookup for the target's kind resolves through an alias, by any
    /// spelling that finds it, and a lookup for aliases finds the alias; a
    /// lookup for another kind does not see it.
    #[test]
    fn test_aliases_name_entries_anywhere() {
        let stack = aliased_stack();
        let v3 = n("openai/whisper/large/large-v3");
        let turbo = n("openai/whisper/large/large-v3-turbo");
        // A lookup for the target's kind resolves through the alias, by any
        // spelling that finds it; a lookup for aliases finds the alias.
        assert_eq!(stack.find_build("large").unwrap(), v3);
        assert_eq!(stack.find_build("turbo").unwrap(), turbo);
        assert_eq!(stack.find_build("whisper/turbo").unwrap(), turbo);
        assert_eq!(stack.find_build("openai/whisper/turbo").unwrap(), turbo);
        assert_eq!(
            stack
                .find("turbo", &[EntryKind::Alias], LeafMatch::Exact)
                .unwrap(),
            n("openai/whisper/turbo")
        );
        assert_eq!(stack.aliases_of(&v3), [n("large")]);
        // The template-class lookup doesn't see a build's alias.
        ErrorMatcher::absent()
            .message_eq("nothing matches `large` (lookup)")
            .has_cause::<CatalogProblem>()
            .assert_err(&stack.find("large", &[EntryKind::TemplateClass], LeafMatch::Exact));
    }

    /// A later catalog retargets an alias by updating it, recorded in its
    /// history.
    #[test]
    fn test_a_later_catalog_retargets_an_alias() {
        let mut stack = aliased_stack();
        // A later catalog retargets an alias by updating or replacing it.
        stack
            .push_yaml(
                "retarget",
                r#"
large:
  $kind: alias
  $merge: update
  $ref: { $path: openai/whisper/large/large-v2, $kind: build }
"#,
            )
            .unwrap();
        assert_eq!(
            stack.find_build("large").unwrap(),
            n("openai/whisper/large/large-v2")
        );
        assert_eq!(
            stack.declaration(&n("large")).unwrap().history().len(),
            2,
            "declared, then updated"
        );
    }

    /// An alias is checked like any reference, names no alias, and sits
    /// where a namespace could hold it.
    #[test]
    fn test_aliases_are_checked() {
        let wrong = refused(
            "big: { $kind: alias, $ref: { $path: openai/whisper/large/large-v3, $kind: template_class } }\n",
        );
        assert!(
            wrong.mentions("which is a build, not a template_class"),
            "{wrong}"
        );
        let missing = refused("big: { $kind: alias, $ref: { $path: large-v9, $kind: build } }\n");
        assert!(
            missing.mentions("no build `large-v9` is visible from `big`"),
            "{missing}"
        );
        let chained = refused(
            r#"
big: { $kind: alias, $ref: { $path: openai/whisper/large/large-v3, $kind: build } }
bigger: { $kind: alias, $ref: { $path: big, $kind: alias } }
"#,
        );
        assert!(chained.mentions("not another alias"), "{chained}");
        let in_build = refused(
            r#"
openai:
  $kind: namespace
  $merge: update
  whisper:
    $kind: namespace
    $merge: update
    large:
      $kind: namespace
      $merge: update
      large-v4:
        $kind: build
        $description: "Not yet."
        $template_class: multilingual
        nick: { $kind: alias, $ref: { $path: large-v3, $kind: build } }
"#,
        );
        assert!(
            in_build.mentions("a build can't hold an alias"),
            "{in_build}"
        );
    }

    /// An alias survives the round trip through the keyed form.
    #[test]
    fn test_an_alias_round_trips() {
        let doc =
            BunsenCatalog::from_yaml("big: { $kind: alias, $ref: { $path: a/b, $kind: build } }\n")
                .unwrap();
        let again = BunsenCatalog::from_yaml(&doc.to_yaml().unwrap()).unwrap();
        assert_eq!(again, doc);
    }

    /// A later entry nearer to an earlier reference than what it resolves to
    /// would capture it, and is refused; a namesake of a contract changes
    /// nothing, as contracts are named in `$contracts`.
    #[test]
    fn test_a_later_catalog_cannot_change_an_earlier_reference() {
        // A name nearer to an earlier catalog's reference than what it
        // resolves to would capture it, and is refused.
        let tag = refused(
            r#"
qwen:
  $kind: namespace
  $merge: update
  qwen3:
    $kind: namespace
    $merge: update
    parameters: { $kind: tag, $type: $count, $description: "Nearer than the root's." }
"#,
        );
        assert!(
            tag.mentions("it would capture `parameters`, written in `qwen/qwen3/"),
            "{tag}"
        );
        assert!(tag.mentions("which resolves to `parameters`"), "{tag}");
        // A contract is named in `$contracts`, which no other catalog
        // writes: a namesake in the namespace changes nothing.
        let mut stack = fixtures::example_stack().unwrap();
        stack
            .push_yaml(
                "namesake",
                r#"
qwen:
  $kind: namespace
  $merge: update
  qwen3-lm: { $kind: namespace, $description: "Not the contract." }
"#,
            )
            .unwrap();
        let b = stack.resolve_build(&n("qwen/qwen3/qwen3-0.6b")).unwrap();
        assert_eq!(b.contract, Some(n("$contracts/qwen3-lm")));
    }

    /// A build using a template class from another branch does not join the
    /// class' scope, but takes its contract.
    #[test]
    fn test_template_classes_nest_without_conferring_membership() {
        let stack = fixtures::example_stack().unwrap();
        let class_scope = n("qwen/qwen3");
        // The class sits in `qwen/qwen3`, and its builds are members of
        // `qwen/qwen3` because they are placed there, not because of it.
        let mut stack2 = stack.clone();
        stack2
            .push_yaml(
                "elsewhere",
                r#"
elsewhere:
  $kind: namespace
  $facet: family
  $description: "Another family."
  borrowed-class:
    $kind: build
    $description: "Uses a Qwen3 class from another branch."
    $template_class: /qwen/qwen3/hybrid
    $join: [qwen]
    $resources: { checkpoint: /qwen/qwen3/qwen3-0.6b/checkpoint, config: /qwen/qwen3/qwen3-0.6b/config, tokenizer: /qwen/qwen3/qwen3-0.6b/tokenizer }
    parameters: 1
"#,
            )
            .unwrap();
        let memberships = stack2.build_memberships(&n("elsewhere/borrowed-class"));
        assert!(!memberships.contains(&class_scope), "{memberships:?}");
        // The class still gives it its contract.
        let b = stack2
            .resolve_build(&n("elsewhere/borrowed-class"))
            .unwrap();
        assert_eq!(b.contract, Some(n("$contracts/qwen3-lm")));
    }

    /// A join may not make a group a member of itself, join a release group
    /// without a release time, or join a tag.
    #[test]
    fn test_join_rules() {
        let cycle = refused(
            r#"
a: { $kind: namespace, $description: "A.", $join: [b] }
b: { $kind: namespace, $description: "B.", $join: [a] }
"#,
        );
        assert!(cycle.mentions("a member of itself"), "{cycle}");

        let plain_release = refused(
            "x: { $kind: namespace, $description: \"X.\", $join: [openai/whisper/large/release] }\n",
        );
        assert!(plain_release.has(CatalogRule::Release), "{plain_release}");

        let not_a_group =
            refused("x: { $kind: namespace, $description: \"X.\", $join: [parameters] }\n");
        assert!(
            not_a_group.mentions("is a tag, not a group"),
            "{not_a_group}"
        );
    }

    /// Two releases whose times overlap in one release group are refused.
    #[test]
    fn test_release_overlap_is_refused() {
        let errors = refused(
            r#"
openai:
  $kind: namespace
  $merge: update
  whisper:
    $kind: namespace
    $merge: update
    large-v4:
      $kind: build
      $description: "An imprecisely dated release."
      $template_class: multilingual
      $join: [{ $group: openai/whisper/large/release, $released: "2023" }]
      $resources: { checkpoint: openai/whisper/large/large-v4/checkpoint, vocabulary: openai/whisper/vocabulary }
      parameters: 1
      checkpoint:
        $kind: resource
        $file: v4.pt
        $format: pytorch
        $sources: [{ $url: "https://x/v4.pt" }]
"#,
        );
        assert!(
            errors.mentions("overlap in `openai/whisper/large/release`"),
            "{errors}"
        );
    }

    /// A build needs the prelude's root template class; a template class'
    /// `$base` must be visible, and may not loop.
    #[test]
    fn test_template_class_rules() {
        let mut empty = BunsenCatalogStack::new();
        let errors = empty
            .push_yaml(
                "only",
                "$formats: {}\n$contracts: {}\nb: { $kind: build, $description: \"B.\" }\n",
            )
            .unwrap_err();
        assert!(errors.mentions("the prelude declares it"), "{errors}");

        let unknown = refused("t: { $kind: template_class, $base: nope, $description: \"T.\" }\n");
        assert!(
            unknown.mentions("no template class `nope` is visible from `t`"),
            "{unknown}"
        );

        let looped = refused(
            r#"
t1: { $kind: template_class, $base: t2, $description: "T1." }
t2: { $kind: template_class, $base: t1, $description: "T2." }
"#,
        );
        assert!(looped.mentions("loops"), "{looped}");
    }

    /// Each bad declaration is reported: no description, listed bool members, a
    /// one-member categorical axis, a bad file path, format, or digest, no
    /// source, a tag shadowing the implied `contract`, and a negative bool tag
    /// or axis name; a name that only starts with `no` passes.
    #[test]
    fn test_declaration_checks() {
        let errors = refused(
            r#"
country: { $kind: facet, $description: "" }
mood: { $kind: axis, $axis: bool, $members: [happy], $description: "M." }
size: { $kind: axis, $axis: categorical, $members: [one], $description: "S." }
contract: { $kind: tag, $type: $text, $description: "Shadows the implied tag." }
no_timestamps: { $kind: tag, $type: $bool, $description: "A negative bool tag." }
non-streaming: { $kind: axis, $axis: bool, $description: "A negative bool axis." }
notes: { $kind: tag, $type: $text, $description: "Not a bool, and not a negative." }
nothing: { $kind: tag, $type: $bool, $description: "`no` without a separator is a word." }
r: { $kind: resource, $file: a/../b, $format: "", $sha256: ABC, $sources: [] }
"#,
        );
        for text in [
            "no description",
            "members are generated",
            "two or more members",
            "not a file path",
            "names its format",
            "lowercase hex SHA-256",
            "at least one source",
            "the tag every build's contract implies",
            "a bool tag is named by its positive: `timestamps`, not `no_timestamps`",
            "a bool axis is named by its positive: `streaming`, not `non-streaming`",
        ] {
            assert!(errors.mentions(text), "{text}: {errors}");
        }
        assert!(!errors.mentions("`notes`"), "{errors}");
        assert!(!errors.mentions("`nothing`"), "{errors}");
    }

    /// The aliases that name `name`, by a scan of every alias: what the
    /// alias index answers.
    fn scanned_aliases_of(
        stack: &BunsenCatalogStack,
        name: &CatalogName,
    ) -> Vec<CatalogName> {
        stack
            .of_kind(EntryKind::Alias)
            .into_iter()
            .filter(|alias| {
                let CatalogEntry::Alias(a) = alias.body() else {
                    return false;
                };
                stack
                    .resolve_ref(alias.name(), &a.target.path)
                    .is_some_and(|t| t.name() == name)
            })
            .map(|alias| alias.name().clone())
            .collect()
    }

    /// The alias index, computed afresh over the stack's state.
    fn fresh_alias_index(stack: &BunsenCatalogStack) -> BTreeMap<CatalogName, Vec<CatalogName>> {
        let mut fresh = stack.clone();
        fresh.forget_memos();
        fresh.aliases_by_target().clone()
    }

    /// `aliases_of` answers from the alias index as a scan of the aliases
    /// does, for aliases to builds and to groups, in declaration order; a
    /// push drops the index, so a later catalog's aliases are found.
    #[test]
    fn test_aliases_of_answers_as_a_scan_does() {
        let mut stack = aliased_stack();
        let v3 = n("openai/whisper/large/large-v3");
        let whisper = n("openai/whisper");
        // Computed in the state below the push.
        assert_eq!(stack.aliases_of(&v3), [n("large")]);
        assert!(stack.aliases_of(&whisper).is_empty());
        stack
            .push_yaml(
                "more-aliases",
                r#"
every-whisper: { $kind: alias, $ref: { $path: openai/whisper, $kind: namespace } }
also-large: { $kind: alias, $ref: { $path: openai/whisper/large/large-v3, $kind: build } }
openai:
  $kind: namespace
  $merge: update
  whisper:
    $kind: namespace
    $merge: update
    the-family: { $kind: alias, $ref: { $path: whisper, $kind: namespace } }
"#,
            )
            .unwrap();
        assert_eq!(stack.aliases_of(&v3), [n("large"), n("also-large")]);
        assert_eq!(
            stack.aliases_of(&whisper),
            [n("every-whisper"), n("openai/whisper/the-family")]
        );
        assert_eq!(
            stack.aliases_of(&n("openai/whisper/large/large-v3-turbo")),
            [n("openai/whisper/turbo")]
        );
        for entry in stack.declarations() {
            assert_eq!(
                stack.aliases_of(entry.name()),
                scanned_aliases_of(&stack, entry.name()),
                "{}",
                entry.name()
            );
        }
    }

    /// The `hf-mirror` contract's text, as a `$contracts` entry.
    fn hf_mirror_contract() -> String {
        crate::data::resources::hub::HF_MIRROR_CONTRACT
            .lines()
            .filter(|l| !l.starts_with('#'))
            .map(|l| format!("  {l}\n"))
            .collect()
    }

    /// A build `name` of the `hf-mirror` contract, serving at `origin`.
    fn mirror_build(
        name: &str,
        origin: &str,
    ) -> String {
        format!(
            "{name}:\n  $kind: build\n  $description: \"A mirror.\"\n  $contract: hf-mirror\n  \
             $args: {{ origin: \"{origin}\" }}\n"
        )
    }

    /// A base catalog declaring the `hf-mirror` contract, and a catalog
    /// over it with the Hub's mirror, a build `m` and an alias `em` to it.
    fn mirrored_stack() -> BunsenCatalogStack {
        let mut stack = BunsenCatalogStack::new();
        stack
            .push_yaml(
                "prelude",
                &format!(
                    r#"
$formats:
  json: {{ $description: "A JSON document.", $files: ["*.json"] }}
$contracts:
{}
  one-file:
    $kind: contract
    $description: "One file."
    $resources: {{ file: {{ $format: [json] }} }}
template_class_root: {{ $kind: template_class, $description: "The root." }}
"#,
                    hf_mirror_contract()
                ),
            )
            .unwrap();
        assert!(stack.hub_origins().is_empty());
        stack
            .push_yaml(
                "hub",
                &format!(
                    "{}m:\n  $kind: build\n  $description: \"M.\"\n  $contract: one-file\n  \
                     $resources: {{ file: file }}\n  file:\n    $kind: resource\n    $file: \
                     config.json\n    $format: json\n    $sources: [{{ $hub: {{ $repo: o/m, \
                     $revision: abc }} }}]\nem: {{ $kind: alias, $ref: {{ $path: m, $kind: build \
                     }} }}\n",
                    mirror_build("hub", "https://huggingface.co")
                ),
            )
            .unwrap();
        stack
    }

    /// The Hub mirror set is computed once per state, and a push drops it:
    /// after each push it is what a scan of the builds reads.
    #[test]
    fn test_the_hub_mirror_set_is_computed_once_per_state() {
        let mut stack = mirrored_stack();
        assert_eq!(stack.hub_origins(), ["https://huggingface.co"]);
        assert_eq!(
            stack.hub_origins_memo.get(),
            Some(&stack.scan_hub_origins())
        );
        stack
            .push_yaml("mirror", &mirror_build("other", "https://mirror.example"))
            .unwrap();
        assert_eq!(
            stack.hub_origins(),
            ["https://huggingface.co", "https://mirror.example"]
        );
        assert_eq!(stack.hub_origins(), stack.scan_hub_origins());
        // A push that declares no mirror computes the set again, the same.
        stack
            .push_yaml(
                "plain",
                "plain: { $kind: alias, $ref: { $path: m, $kind: build } }\n",
            )
            .unwrap();
        assert_eq!(stack.hub_origins_memo.get(), None);
        assert_eq!(stack.hub_origins(), stack.scan_hub_origins());
        assert_eq!(stack.hub_origins().len(), 2);
    }

    /// A refused import leaves the memos as they were: they answer as a
    /// fresh computation over the state, which the import left as it was.
    #[test]
    fn test_a_refused_import_leaves_the_memos_as_they_were() {
        let mut stack = mirrored_stack();
        let m = n("m");
        let origins = stack.hub_origins();
        let aliases = stack.aliases_of(&m);
        assert_eq!(aliases, [n("em")]);
        let index = stack.aliases_by_target().clone();
        // A mirror and an alias that would be fine on their own, and a
        // conflict.
        let errors = stack
            .push_yaml(
                "half-good",
                &format!(
                    "{}em2: {{ $kind: alias, $ref: {{ $path: m, $kind: build }} }}\nm: {{ $kind: \
                     namespace, $description: \"A conflict.\" }}\n",
                    mirror_build("third", "https://third.example")
                ),
            )
            .unwrap_err();
        assert!(errors.has(CatalogRule::Conflict), "{errors}");
        assert!(stack.declaration(&n("em2")).is_none());
        assert_eq!(stack.hub_origins_memo.get(), Some(&origins));
        assert_eq!(stack.aliases_memo.get(), Some(&index));
        assert_eq!(stack.hub_origins(), stack.scan_hub_origins());
        assert_eq!(stack.aliases_of(&m), scanned_aliases_of(&stack, &m));
        assert_eq!(stack.aliases_by_target(), &fresh_alias_index(&stack));
        // A catalog refused by its validation, after it was applied, too.
        let errors = stack
            .push_yaml(
                "dangling",
                &format!(
                    "{}em3: {{ $kind: alias, $ref: {{ $path: nothing, $kind: build }} }}\n",
                    mirror_build("fourth", "https://fourth.example")
                ),
            )
            .unwrap_err();
        assert!(errors.has(CatalogRule::Reference), "{errors}");
        assert_eq!(stack.hub_origins(), origins);
        assert_eq!(stack.aliases_of(&m), aliases);
        assert_eq!(stack.aliases_by_target(), &fresh_alias_index(&stack));
    }

    /// An alias's reference is one a later catalog can't capture, and the
    /// validation that computes the alias index records every alias's
    /// reference, as a scan of the aliases does, though the state below had
    /// computed the index already.
    #[test]
    fn test_a_later_catalog_cannot_capture_an_alias_reference() {
        let deep_alias = r#"
openai:
  $kind: namespace
  $merge: update
  whisper:
    $kind: namespace
    $merge: update
    small-qwen: { $kind: alias, $ref: { $path: qwen/qwen3/qwen3-0.6b, $kind: build } }
"#;
        // Nearer to the alias than the root's `qwen`.
        let capture = r#"
openai:
  $kind: namespace
  $merge: update
  qwen:
    $kind: namespace
    $description: "Nearer."
    qwen3:
      $kind: namespace
      $description: "Nearer."
      qwen3-0.6b: { $kind: namespace, $description: "Nearer." }
"#;
        let captured = "it would capture `qwen/qwen3/qwen3-0.6b`, written in \
                        `openai/whisper/small-qwen`";
        let mut stack = fixtures::example_stack().unwrap();
        stack.push_yaml("deep-alias", deep_alias).unwrap();
        let errors = stack.clone().push_yaml("capture", capture).unwrap_err();
        assert!(errors.mentions(captured), "{errors}");

        // Drop the record the alias's own check made, and compute the index
        // outside a validation, which records nothing.
        let from = n("openai/whisper/small-qwen");
        stack
            .resolved
            .retain(|(written_in, _), _| written_in != &from);
        assert_eq!(
            stack.aliases_of(&n("qwen/qwen3/qwen3-0.6b")),
            [from.clone()]
        );
        assert!(
            !stack
                .resolved
                .keys()
                .any(|(written_in, _)| written_in == &from)
        );
        // A catalog declaring a build: its validation resolves the build,
        // which computes the index again and records the alias's reference.
        stack
            .push_yaml(
                "a-build",
                r#"
qwen:
  $kind: namespace
  $merge: update
  qwen3:
    $kind: namespace
    $merge: update
    qwen3-0.6b-again:
      $kind: build
      $description: "Qwen3-0.6B, declared again under another name."
      $license: Apache-2.0
      $template_class: hybrid
      $resources: { checkpoint: qwen3-0.6b/checkpoint, config: qwen3-0.6b/config, tokenizer: qwen3-0.6b/tokenizer }
      parameters: 600000000
"#,
            )
            .unwrap();
        assert!(
            stack
                .resolved
                .keys()
                .any(|(written_in, _)| written_in == &from)
        );
        let errors = stack.push_yaml("capture", capture).unwrap_err();
        assert!(errors.mentions(captured), "{errors}");
    }
}
