//! [`CatalogExtArgs`]: the catalog extensions a command line adds.

use std::path::PathBuf;

use bunsen::{
    data::catalog::{
        BunsenCatalogStack,
        CatalogExtension,
        install_catalog_extensions,
        process::extend_stack,
    },
    errors::BunsenResult,
};

/// The label of a `--catalog-ext-yaml` text, before its 1-based index.
const INLINE_LABEL: &str = "yaml-";

/// The catalog extensions a command line adds, imported over the program's
/// base catalog: `--catalog-ext-path` files first, then `--catalog-ext-yaml`
/// texts, each in the order given.
///
/// For `#[command(flatten)]` at a binary's top level, so the flags come
/// before the subcommand: they extend the catalog of the whole process, not
/// one command's. (Not clap's `global`: given both before and after a
/// subcommand, a global flag keeps only the later values.) A program whose
/// base is
/// the built-in catalog installs them as the process catalog
/// ([`install`](Self::install)), so every load sees them; one with another
/// base imports them over it ([`extend`](Self::extend)).
#[derive(clap::Args, Debug, Clone, Default)]
pub struct CatalogExtArgs {
    /// A catalog extension file, imported over the base catalog.
    ///
    /// Repeatable, each imported over the ones before, ahead of every
    /// `--catalog-ext-yaml`. YAML, or JSON by its `.json` extension. An
    /// extension adds builds, template classes, groups and resources, and
    /// (by `$merge`) updates or replaces what the catalog declares; it never
    /// declares contracts.
    #[arg(long = "catalog-ext-path", value_name = "PATH")]
    pub paths: Vec<PathBuf>,

    /// A catalog extension, as YAML text.
    ///
    /// Repeatable, imported after every `--catalog-ext-path`, in order;
    /// labelled `yaml-1`, `yaml-2`, ... where layers are named.
    #[arg(long = "catalog-ext-yaml", value_name = "YAML")]
    pub yamls: Vec<String>,
}

impl CatalogExtArgs {
    /// Whether `label` is a `--catalog-ext-yaml` text's: `yaml-1`, `yaml-2`,
    /// ..., which name no file.
    pub fn is_inline_label(label: &str) -> bool {
        label
            .strip_prefix(INLINE_LABEL)
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
    }

    /// Whether the command line adds no extension.
    pub fn is_empty(&self) -> bool {
        self.paths.is_empty() && self.yamls.is_empty()
    }

    /// The extensions, read, in import order: the files, then the texts.
    ///
    /// # Errors
    /// A file that can't be read ([`CatalogExtension::from_path`]).
    pub fn extensions(&self) -> BunsenResult<Vec<CatalogExtension>> {
        let mut extensions = self
            .paths
            .iter()
            .map(CatalogExtension::from_path)
            .collect::<BunsenResult<Vec<_>>>()?;
        extensions.extend(self.yamls.iter().enumerate().map(|(i, yaml)| {
            CatalogExtension::from_yaml(format!("{INLINE_LABEL}{}", i + 1), yaml)
        }));
        Ok(extensions)
    }

    /// Installs the extensions as the process catalog's
    /// ([`install_catalog_extensions`]); nothing when there are none. Call it
    /// before anything reads the catalog.
    ///
    /// # Errors
    /// As [`extensions`](Self::extensions) and
    /// [`install_catalog_extensions`]: an extension that doesn't import, or a
    /// catalog read already.
    pub fn install(&self) -> BunsenResult<()> {
        if self.is_empty() {
            return Ok(());
        }
        install_catalog_extensions(self.extensions()?)
    }

    /// `base` with the extensions imported over it.
    ///
    /// # Errors
    /// As [`extensions`](Self::extensions) and [`extend_stack`].
    pub fn extend(
        &self,
        base: BunsenCatalogStack,
    ) -> BunsenResult<BunsenCatalogStack> {
        extend_stack(base, &self.extensions()?)
    }
}
