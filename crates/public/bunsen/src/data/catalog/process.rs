//! The process catalog: the built-in catalog ([`builtin_stack`]) with the
//! extensions a program installs over it, the one catalog every kit's
//! provider, every menu and every lookup reads.
//!
//! A program installs its extensions once, before anything reads the
//! catalog ([`install_catalog_extensions`]): `bunsen-tool`'s
//! `--catalog-ext-path` and `--catalog-ext-yaml`. The first read fixes them,
//! so every load in the process, a command's helper models' among them,
//! sees the same catalog. An extension imports over the built-in layers as
//! any catalog does ([`BunsenCatalogStack::push`]): it adds builds, template
//! classes, groups and resources, and by `$merge` updates or replaces what
//! they declare, but never declares contracts.

use alloc::{
    collections::BTreeMap,
    format,
    string::{
        String,
        ToString,
    },
    sync::Arc,
    vec::Vec,
};
use std::{
    path::{
        Path,
        PathBuf,
    },
    sync::OnceLock,
};

use crate::{
    data::{
        builds::GEOMETRY,
        catalog::{
            BunsenCatalog,
            BunsenCatalogStack,
            CatalogName,
            ResolvedBuild,
            builtin::{
                builtin_stack,
                find_spelling,
            },
            document::{
                CatalogEntry,
                EntryKind,
                ResourceEntry,
            },
            error::{
                CatalogErrorExt,
                CatalogRule,
                catalog_error,
            },
            presets::ResolvedPresetSet,
        },
        resources::ResourceSet,
    },
    errors::{
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
        ResultContext,
        sys_at,
    },
};

/// A catalog extension, read: its label, the file it came from, and its
/// text, YAML or (by a `.json` file's extension) JSON.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogExtension {
    label: String,
    path: Option<PathBuf>,
    text: String,
    json: bool,
}

impl CatalogExtension {
    /// The extension in the file at `path`, labelled by its file stem, as
    /// [`BunsenCatalogStack::push_file`] labels it.
    ///
    /// # Errors
    /// The read's failure, sorted by [`sys_at`]:
    /// [`Absent`](crate::errors::BunsenErrorCategory::Absent) for a file that is
    /// missing or forbidden.
    pub fn from_path(path: impl AsRef<Path>) -> BunsenResult<Self> {
        let path = path.as_ref();
        let label = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        let text = std::fs::read_to_string(path)
            .map_err(sys_at("read", path))
            .with_context(|| format!("the catalog layer `{label}`"))?;
        Ok(Self {
            label,
            path: Some(path.to_path_buf()),
            text,
            json: path.extension().is_some_and(|x| x == "json"),
        })
    }

    /// The extension `yaml`, labelled `label`.
    pub fn from_yaml(
        label: impl Into<String>,
        yaml: impl Into<String>,
    ) -> Self {
        Self {
            label: label.into(),
            path: None,
            text: yaml.into(),
            json: false,
        }
    }

    /// Its label: what the stack's layers and its problems name it by.
    pub fn label(&self) -> &str {
        &self.label
    }

    /// The file it was read from, if any.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Imports it over `stack`.
    ///
    /// # Errors
    /// A [`CatalogRule::Parse`] problem, or every problem
    /// [`BunsenCatalogStack::push`] finds; `stack` is left as it was.
    pub fn push_onto(
        &self,
        stack: &mut BunsenCatalogStack,
    ) -> BunsenResult<()> {
        let document = if self.json {
            BunsenCatalog::from_json(&self.text)
        } else {
            BunsenCatalog::from_yaml(&self.text)
        }
        .map_err(|e| e.in_layer(&self.label))?;
        stack.push(self.label.clone(), self.path.clone(), document)
    }
}

/// `base` with `extensions` imported over it, in order.
///
/// # Errors
/// The first extension that doesn't import, as
/// [`CatalogExtension::push_onto`].
pub fn extend_stack(
    mut base: BunsenCatalogStack,
    extensions: &[CatalogExtension],
) -> BunsenResult<BunsenCatalogStack> {
    for extension in extensions {
        extension.push_onto(&mut base)?;
    }
    Ok(base)
}

/// The installed extensions, fixed at the first install or the first read,
/// whichever comes first.
static EXTENSIONS: OnceLock<Vec<CatalogExtension>> = OnceLock::new();

/// The process catalog's one import ([`process_catalog`]).
static PROCESS_STACK: OnceLock<BunsenResult<Arc<BunsenCatalogStack>>> = OnceLock::new();

/// Installs `extensions` over the built-in catalog, in order, as the
/// process catalog: what every later read sees.
///
/// Each is imported here, so a bad one is refused now, naming its layer,
/// rather than at the first load; the import is the process catalog's
/// ([`process_catalog`]).
///
/// # Errors
/// - As [`extend_stack`], over [`builtin_stack`].
/// - [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), blamed on
///   the [`Caller`](crate::errors::BunsenBlame::Caller), once anything has read
///   the process catalog, or extensions were installed already: its extensions
///   are fixed by then.
pub fn install_catalog_extensions(extensions: Vec<CatalogExtension>) -> BunsenResult<()> {
    let stack = extend_stack(builtin_stack()?, &extensions)?;
    EXTENSIONS.set(extensions).map_err(|_| {
        BunsenError::constraint(
            "the process catalog's extensions are installed before its first read, and once: \
             it was read, or extended, already",
        )
    })?;
    // A read since the extensions were set imported them too, the same
    // stack: either import serves.
    let _ = PROCESS_STACK.set(Ok(Arc::new(stack)));
    Ok(())
}

/// The process catalog's extensions, in import order; none when none were
/// installed. Reading them fixes them.
pub fn catalog_extensions() -> &'static [CatalogExtension] {
    EXTENSIONS.get_or_init(Vec::new)
}

/// The process catalog, as a stack imported anew: the built-in catalog
/// ([`builtin_stack`]), then the installed extensions
/// ([`install_catalog_extensions`]). What reads the catalog takes the one
/// import [`process_catalog`] shares; this is for a stack of one's own, to
/// import more catalogs over.
///
/// # Errors
/// As [`builtin_stack`]; as [`extend_stack`], which an installed extension
/// passed already.
pub fn process_stack() -> BunsenResult<BunsenCatalogStack> {
    extend_stack(builtin_stack()?, catalog_extensions())
}

/// The process catalog's stack ([`process_stack`]), imported once in a
/// process and shared by every thread: what the commands choose among, and
/// what [`ProcessCatalog`] resolves. The import is
/// [`install_catalog_extensions`]'s, or else the first call's, which fixes
/// the extensions.
///
/// # Errors
/// As [`process_stack`]: the error the import gave, on every call.
pub fn process_catalog() -> BunsenResult<Arc<BunsenCatalogStack>> {
    PROCESS_STACK
        .get_or_init(|| process_stack().map(Arc::new))
        .clone()
}

/// The architectures of `contract` (`resnet-classifier`) in the process
/// catalog ([`ProcessCatalog::architectures`]): each template class whose
/// contract it is and which names an [`ARCHITECTURE`], with the geometry it
/// states, in the catalog's order.
///
/// # Errors
/// As [`ProcessCatalog::get`].
pub fn catalog_architectures(contract: &str) -> BunsenResult<Vec<CatalogArchitecture>> {
    Ok(ProcessCatalog::get()?.architectures(contract).to_vec())
}

/// The geometry of `contract`'s architecture `name`, as its class states
/// it ([`catalog_architectures`]).
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported), naming the
/// contract's architectures, when none is `name`;
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) for a
/// geometry that doesn't read as `C`; as [`catalog_architectures`].
pub fn architecture_geometry<C: serde::de::DeserializeOwned>(
    contract: &str,
    name: &str,
) -> BunsenResult<C> {
    let architectures = catalog_architectures(contract)?;
    let found = architectures
        .iter()
        .find(|a| a.name == name)
        .ok_or_else(|| {
            BunsenError::unsupported(format!(
                "{name}: no `{contract}` architecture; the catalog's are {}",
                architectures
                    .iter()
                    .map(|a| a.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        })?;
    serde_json::from_value(found.geometry.clone()).or_category_with(
        BunsenErrorCategory::Malformed,
        || {
            format!(
                "{}: its geometry isn't a `{contract}` geometry",
                found.class
            )
        },
    )
}

/// The names of `contract`'s architectures ([`catalog_architectures`]).
///
/// # Errors
/// As [`catalog_architectures`].
pub fn architecture_names(contract: &str) -> BunsenResult<Vec<String>> {
    Ok(catalog_architectures(contract)?
        .into_iter()
        .map(|a| a.name.to_string())
        .collect())
}

/// The geometry the process catalog's build `name` states as its
/// [`GEOMETRY`] argument, as `C`: the shape a build of a contract that takes
/// its geometry as an argument (Whisper's, Qwen3-ASR's `stated`) is built
/// in. `name` is any spelling [`ProcessCatalog::build`] answers.
///
/// # Errors
/// As [`ProcessCatalog::build`];
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a build
/// that states no geometry;
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) for a
/// geometry that doesn't read as `C`.
pub fn build_geometry<C: serde::de::DeserializeOwned>(name: &str) -> BunsenResult<C> {
    let build = ProcessCatalog::get()?.build(name)?;
    let arg = build.args.get(GEOMETRY).ok_or_else(|| {
        BunsenError::unsupported(format!("{}: it states no geometry", build.name))
    })?;
    serde_json::from_value(arg.value.clone())
        .or_category_with(BunsenErrorCategory::Malformed, || {
            format!("{}: its geometry doesn't read as the kit's", build.name)
        })
}

/// The process catalog, resolved once in a process: every build with its
/// aliases, every template class's presets, every contract's description,
/// and every resource, of the built-in layers and the installed extensions
/// ([`process_catalog`], whose stack it keeps).
///
/// ```rust
/// # #[cfg(feature = "kits")] {
/// use bunsen::data::catalog::ProcessCatalog;
///
/// let catalog = ProcessCatalog::get()?;
/// let build = catalog.build("qwen3-0.6b")?;
/// assert_eq!(build.name.to_string(), "qwen/qwen3/qwen3-0.6b");
/// assert!(build.resource_set().get("checkpoint").is_some());
/// # }
/// # Ok::<(), bunsen::errors::BunsenError>(())
/// ```
#[derive(Debug)]
pub struct ProcessCatalog {
    /// The stack it resolves.
    stack: Arc<BunsenCatalogStack>,
    builds: Vec<ResolvedBuild>,
    /// The Hub mirror set, in the catalog's order.
    hub_origins: Vec<String>,
    /// The names a lookup tests, each with its build's index: the build's
    /// full name and each of its aliases'.
    names: Vec<(CatalogName, usize)>,
    classes: BTreeMap<CatalogName, ResolvedPresetSet>,
    contracts: BTreeMap<CatalogName, String>,
    resources: BTreeMap<CatalogName, ResourceEntry>,
    /// Each contract's architectures, by the contract's full name.
    architectures: BTreeMap<CatalogName, Vec<CatalogArchitecture>>,
}

/// The tag a template class names its architecture by (timm's `resnet50`).
pub const ARCHITECTURE: &str = "architecture";

/// One architecture of a contract, as the catalog states it: a template
/// class that names it with the [`ARCHITECTURE`] tag, and the geometry the
/// class states.
#[derive(Clone, Debug, PartialEq)]
pub struct CatalogArchitecture {
    /// The architecture's name, by its upstream's (`resnet50`).
    pub name: String,

    /// The class's full name (`resnet/resnet50`).
    pub class: CatalogName,

    /// The geometry the class states (`$args.geometry`), as it serializes.
    pub geometry: serde_json::Value,
}

impl ProcessCatalog {
    /// The process catalog, resolved from its one import
    /// ([`process_catalog`]) the first time it is asked for; that read fixes
    /// its extensions ([`install_catalog_extensions`]).
    ///
    /// # Errors
    /// As [`process_catalog`] and [`BunsenCatalogStack::resolve_build`],
    /// under the frame "the process catalog", on every call.
    pub fn get() -> BunsenResult<&'static ProcessCatalog> {
        static PROCESS: OnceLock<BunsenResult<ProcessCatalog>> = OnceLock::new();
        PROCESS
            .get_or_init(|| process_catalog().and_then(Self::resolve))
            .as_ref()
            .map_err(|e| e.clone().context("the process catalog"))
    }

    /// `stack`, resolved.
    fn resolve(stack: Arc<BunsenCatalogStack>) -> BunsenResult<Self> {
        let mut builds = Vec::new();
        let mut names = Vec::new();
        for build in stack.of_kind(EntryKind::Build) {
            let build = stack.resolve_build(build.name())?;
            names.push((build.name.clone(), builds.len()));
            names.extend(build.aliases.iter().map(|a| (a.clone(), builds.len())));
            builds.push(build);
        }
        let mut classes = BTreeMap::new();
        let mut architectures: BTreeMap<CatalogName, Vec<CatalogArchitecture>> = BTreeMap::new();
        let tag = crate::data::catalog::CatalogRef::parse(ARCHITECTURE)?;
        for class in stack.of_kind(EntryKind::TemplateClass) {
            let name = class.name().clone();
            let resolved = stack.resolve_template_class(&name)?;
            if let CatalogEntry::TemplateClass(entry) = class.body()
                && let Some(serde_json::Value::String(architecture)) = entry.tags.get(&tag)
                && let Some(contract) = &resolved.contract
            {
                architectures
                    .entry(contract.clone())
                    .or_default()
                    .push(CatalogArchitecture {
                        name: architecture.clone(),
                        class: name.clone(),
                        geometry: entry
                            .args
                            .get("geometry")
                            .cloned()
                            .unwrap_or(serde_json::Value::Null),
                    });
            }
            classes.insert(name, resolved.presets);
        }
        let mut resources = BTreeMap::new();
        for resource in stack.of_kind(EntryKind::Resource) {
            if let CatalogEntry::Resource(r) = resource.body() {
                resources.insert(resource.name().clone(), r.clone());
            }
        }
        let mut contracts = BTreeMap::new();
        for contract in stack.of_kind(EntryKind::Contract) {
            if let CatalogEntry::Contract(c) = contract.body() {
                contracts.insert(contract.name().clone(), c.description.clone());
            }
        }
        Ok(Self {
            hub_origins: stack.hub_origins(),
            stack,
            builds,
            names,
            classes,
            contracts,
            resources,
            architectures,
        })
    }

    /// The architectures of `contract` (`resnet-classifier`): each template
    /// class whose contract it is and which names an [`ARCHITECTURE`], with
    /// the geometry it states, in the catalog's order; none for a contract
    /// with none, or none at all.
    pub fn architectures(
        &self,
        contract: &str,
    ) -> &[CatalogArchitecture] {
        crate::data::catalog::CatalogRef::parse(contract)
            .ok()
            .map(|r| CatalogName::contracts_root().join(r.path()))
            .and_then(|name| self.architectures.get(&name))
            .map_or(&[], Vec::as_slice)
    }

    /// The stack it resolves: the process catalog's one import
    /// ([`process_catalog`]).
    pub fn stack(&self) -> &Arc<BunsenCatalogStack> {
        &self.stack
    }

    /// Every build, resolved, in the catalog's order.
    pub fn builds(&self) -> &[ResolvedBuild] {
        &self.builds
    }

    /// The build `name` names: its full name, or any spelling the catalog's
    /// lookups take (`qwen/qwen3-0.6b`, `qwen3-0.6b`, case aside), or an
    /// alias's.
    ///
    /// # Errors
    /// [`Absent`](crate::errors::BunsenErrorCategory::Absent) for a name no
    /// build, or more than one, answers to.
    pub fn build(
        &self,
        name: &str,
    ) -> BunsenResult<&ResolvedBuild> {
        let found = find_spelling(&self.names, name, |i| self.builds[i].name.to_string())?;
        found.map(|i| &self.builds[i]).ok_or_else(|| {
            catalog_error(
                CatalogRule::Lookup,
                format!("the process catalog has no build `{name}`"),
            )
        })
    }

    /// The resource `name` names, by its full name
    /// (`openai/whisper/multilingual.tiktoken`), as a set that holds it in
    /// `slot`: what code that names a file of the catalog's loads, such as a
    /// checkpoint's vocabulary. A sharded resource is its index and shards.
    ///
    /// # Errors
    /// [`Absent`](crate::errors::BunsenErrorCategory::Absent) for a resource the
    /// catalog doesn't have.
    pub fn resource(
        &self,
        name: &str,
        slot: &str,
    ) -> BunsenResult<ResourceSet> {
        let full = CatalogName::parse(name)?;
        let entry = self.resources.get(&full).ok_or_else(|| {
            catalog_error(
                CatalogRule::Lookup,
                format!("the process catalog has no resource `{name}`"),
            )
        })?;
        Ok(entry.to_slot_set(&full.to_string(), slot, &self.hub_origins))
    }

    /// The presets of the template class `class`, by its full name
    /// (`openai/whisper/multilingual`): what a kit gives a model of the class
    /// that no build describes, such as a given resource set's.
    ///
    /// # Errors
    /// [`Absent`](crate::errors::BunsenErrorCategory::Absent) for a class the
    /// catalog doesn't have.
    pub fn template_presets(
        &self,
        class: &str,
    ) -> BunsenResult<ResolvedPresetSet> {
        let name = CatalogName::parse(class)?;
        self.classes.get(&name).cloned().ok_or_else(|| {
            catalog_error(
                CatalogRule::Lookup,
                format!("the process catalog has no template class `{class}`"),
            )
        })
    }

    /// The Hub mirror set: the origins every Hub fetch tries, in order
    /// ([`BunsenCatalogStack::hub_origins`]); the Hub's own first.
    pub fn hub_origins(&self) -> &[String] {
        &self.hub_origins
    }

    /// The description of the contract `name`, by its full name under
    /// `$contracts`.
    pub fn contract_description(
        &self,
        name: &CatalogName,
    ) -> Option<&str> {
        self.contracts.get(name).map(String::as_str)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::{
        BunsenBlame,
        testing::ErrorMatcher,
    };

    /// An extension of a build that reuses `qwen3-0.6b`'s files under its own
    /// name.
    #[cfg(feature = "kits")]
    const LOCAL_QWEN: &str = r#"
qwen:
  $kind: namespace
  $merge: update
  qwen3:
    $kind: namespace
    $merge: update
    local-qwen:
      $kind: build
      $description: "Qwen3-0.6B, under a local name."
      $template_class: hybrid
      $contract: qwen3-lm
      $resources:
        checkpoint: qwen/qwen3/qwen3-0.6b/checkpoint
        config: qwen/qwen3/qwen3-0.6b/config
        generation_config: qwen/qwen3/qwen3-0.6b/generation_config
        tokenizer: qwen/qwen3/qwen3-0.6b/tokenizer
        tokenizer_config: qwen/qwen3/qwen3-0.6b/tokenizer_config
      language: [en]
      parameters: 600000000
"#;

    /// Extensions import over the base in order, each a layer under its
    /// label; a kit's provider over the extended stack serves the new build.
    #[cfg(feature = "kits")]
    #[test]
    fn test_extensions_extend_the_builtin_stack() {
        let base = builtin_stack().unwrap();
        let layers = base.layers().len();
        let stack = extend_stack(
            base,
            &[
                CatalogExtension::from_yaml("local", LOCAL_QWEN),
                CatalogExtension::from_yaml(
                    "more",
                    "more: {$kind: namespace, $description: More.}",
                ),
            ],
        )
        .unwrap();
        let labels: Vec<&str> = stack.layers()[layers..].iter().map(|l| l.label()).collect();
        assert_eq!(labels, ["local", "more"]);
        let resolved = ProcessCatalog::resolve(Arc::new(stack)).unwrap();
        let provider = resolved.provider("qwen3-lm").unwrap();
        assert_eq!(
            provider
                .find("local-qwen")
                .unwrap()
                .unwrap()
                .name
                .to_string(),
            "qwen/qwen3/local-qwen"
        );
    }

    /// An extension that doesn't import is refused under its label, the
    /// stack it was given left out.
    #[test]
    fn test_a_bad_extension_names_its_layer() {
        let err = extend_stack(
            builtin_stack().unwrap(),
            &[CatalogExtension::from_yaml(
                "bad",
                "local: {$kind: namespace}",
            )],
        )
        .unwrap_err();
        assert!(err.to_string().contains("[bad]"), "{err}");
        assert!(
            install_catalog_extensions(vec![CatalogExtension::from_yaml(
                "bad",
                "local: {$kind: namespace}"
            )])
            .is_err()
        );
    }

    /// A file's extension is labelled by its stem, and read as JSON by its
    /// `.json` extension.
    #[test]
    fn test_an_extension_file_is_labelled_by_its_stem() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("local.json");
        std::fs::write(
            &path,
            r#"{"local": {"$kind": "namespace", "$description": "Local."}}"#,
        )
        .unwrap();
        let extension = CatalogExtension::from_path(&path).unwrap();
        assert_eq!(extension.label(), "local");
        assert_eq!(extension.path(), Some(path.as_path()));
        let stack = extend_stack(builtin_stack().unwrap(), &[extension]).unwrap();
        assert_eq!(stack.layers().last().unwrap().label(), "local");

        ErrorMatcher::absent()
            .blame(BunsenBlame::User)
            .message_contains("missing.yml")
            .frame_contains("the catalog layer `missing`")
            .has_cause::<std::io::Error>()
            .assert_err(&CatalogExtension::from_path(dir.path().join("missing.yml")));
    }

    /// The process catalog is imported once in a process: every thread's
    /// [`process_catalog`] is the one stack, and [`ProcessCatalog`] resolves
    /// that stack.
    #[test]
    fn test_the_process_catalog_is_imported_once() {
        let stack = process_catalog().unwrap();
        let other = std::thread::spawn(|| process_catalog().unwrap())
            .join()
            .unwrap();
        assert!(Arc::ptr_eq(&stack, &other));
        assert!(Arc::ptr_eq(&stack, ProcessCatalog::get().unwrap().stack()));
    }

    /// Once the process catalog is read, its extensions are fixed: an
    /// install is refused.
    #[test]
    fn test_an_install_after_a_read_is_refused() {
        process_catalog().unwrap();
        ErrorMatcher::constraint()
            .blame(BunsenBlame::Caller)
            .message_contains("before its first read")
            .assert_err(&install_catalog_extensions(Vec::new()));
    }
}
