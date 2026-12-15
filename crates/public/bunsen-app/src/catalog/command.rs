use bunsen::{
    data::catalog::BunsenCatalogStack,
    errors::{
        BunsenBlame,
        BunsenError,
        BunsenResult,
    },
};
use clap::Subcommand;

use super::{
    AliasView,
    DumpFormat,
    PresetArgs,
    inspect::*,
    resolve::{
        resolve,
        revisions,
    },
    select,
    tree,
};

/// The build catalogs' commands, over the catalog the binary gives.
///
/// bunsen-tool's is the process catalog: the built-in catalog
/// ([`builtin_stack`](bunsen::data::catalog::builtin_stack)) with the
/// extensions its command line installs
/// ([`CatalogExtArgs`](super::CatalogExtArgs)).
#[derive(clap::Args, Debug)]
pub struct CatalogCommand {
    #[command(subcommand)]
    action: CatalogAction,
}

impl CatalogCommand {
    /// Runs the command over `stack`, printing its output to stdout.
    ///
    /// # Errors
    /// A [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)/[`User`](bunsen::errors::BunsenBlame::User)
    /// error for a request the catalog refuses.
    pub fn run(
        &self,
        stack: BunsenCatalogStack,
    ) -> BunsenResult<()> {
        let mut out = String::new();
        let result = self.run_into(stack, &mut out);
        print!("{out}");
        result.map_err(|e| BunsenError::constraint(e).with_blame(BunsenBlame::User))
    }

    /// Runs the command over `stack`, writing its output to `out`.
    ///
    /// # Errors
    /// What went wrong, for a person.
    pub fn run_into(
        &self,
        stack: BunsenCatalogStack,
        out: &mut String,
    ) -> Result<(), String> {
        match &self.action {
            CatalogAction::Layers => layers(out, &stack),
            CatalogAction::Show { name } => show(out, &stack, name)?,
            CatalogAction::Resolve {
                build,
                presets,
                patch,
            } => resolve(out, &stack, build, presets, patch)?,
            CatalogAction::Select(args) => select::select(out, &stack, (**args).clone())?,
            CatalogAction::Dump { format } => tree::dump(out, &stack, *format)?,
            CatalogAction::Tree {
                root,
                kinds,
                all,
                aliases,
                depth,
            } => tree::tree(out, &stack, root.as_deref(), kinds, *all, *aliases, *depth)?,
            CatalogAction::Revisions { build } => revisions(out, &stack, build)?,
            CatalogAction::Releases { group } => releases(out, &stack, group)?,
        }
        Ok(())
    }
}

/// A `catalog` subcommand.
#[derive(Subcommand, Debug)]
pub enum CatalogAction {
    /// The imported catalogs, in import order.
    Layers,

    /// One entry: its kind, its history, and its merged fields.
    Show {
        /// The entry, by any unambiguous name.
        name: String,
    },

    /// A build, resolved: chain, memberships, tags, presets, dependencies.
    Resolve {
        /// The build, by any unambiguous name, or `row@revision`.
        ///
        /// `row@revision` is the row at one of its other revisions
        /// (`catalog revisions`).
        build: String,
        #[command(flatten)]
        presets: PresetArgs,
        /// A merge patch applied after the presets (YAML or JSON).
        ///
        /// Repeatable, merged in order.
        #[arg(long)]
        patch: Vec<String>,
    },

    /// Select builds through a pipeline of stages, printed as YAML.
    ///
    /// The output: the composed query, why, the presets applied, and the
    /// result in order, each build resolved with its weight. The names are
    /// one `from`, then each `--select`'s stages, then each `--unset`;
    /// `--on`, `--off` and `--preset` are the presets applied, and the prefix
    /// that keeps only the builds that can take them. `--select-help` shows
    /// the select language.
    Select(Box<select::SelectArgs>),

    /// The imported catalogs, in import order, as one sequence.
    ///
    /// Each item's `layer`, `path` and `catalog`, the document in its keyed
    /// form.
    Dump {
        /// The output format.
        #[arg(long, value_enum, default_value_t = DumpFormat::Yml)]
        format: DumpFormat,
    },

    /// The namespace as a directory view, from the root's entries or one entry.
    ///
    /// `name: description` for a namespace, `name: aliases {axes}
    /// description` for a build, `name -> target` for an alias. By default
    /// it shows namespaces, builds and the aliases that name them.
    Tree {
        /// The entry to start from, by any unambiguous name; the root when
        /// absent.
        root: Option<String>,
        /// Show only entries of these kinds (repeatable).
        ///
        /// The containers on the way to them show too.
        #[arg(long = "kind", value_name = "KIND", conflicts_with = "all")]
        kinds: Vec<String>,
        /// Show every kind of entry.
        ///
        /// Contracts, releases, template classes, resources, tags, axes and
        /// facets too.
        #[arg(long)]
        all: bool,
        /// Where aliases show: on their build's line, as entries, both, or not
        /// at all.
        ///
        /// On their build's line (`inline`), as entries where they sit
        /// (`entries`), both, or not at all.
        #[arg(long, value_enum, default_value_t = AliasView::Both)]
        aliases: AliasView,
        /// How many levels below the start to show.
        #[arg(long)]
        depth: Option<usize>,
    },

    /// A build's other revisions: each one's name and commit.
    ///
    /// The commits of its repo it can be had at besides its own, as
    /// `row@revision`.
    Revisions {
        /// The build, by any unambiguous name.
        build: String,
    },

    /// A release group's members, oldest first.
    Releases {
        /// The release group, by any unambiguous name.
        group: String,
    },
}
