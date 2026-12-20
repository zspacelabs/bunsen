//! Where rustdoc documents each registry item, found with `syn`: the item's
//! kind, and the page it has, as a URL into the API docs.
//!
//! rustdoc gives an item its page where it is defined when every module on
//! the way there is public and shown; a re-export of it is then a line on
//! its module's page, unless the re-export is `#[doc(inline)]`. An item
//! defined out of sight, in a private or `#[doc(hidden)]` module, is
//! documented where it is re-exported, as if it were defined there. A
//! registry path's page follows these rules segment by segment:
//! `bunsen::blocks::maps::MapResidual2d`, a struct of the private module
//! `maps::map_residual_2d` that `maps` re-exports, is
//! `blocks/maps/struct.MapResidual2d.html`.
//!
//! `cfg` attributes are not read: every item counts, as if docs.rs built
//! every feature. A path that goes outside the scanned crates (an external
//! crate's re-export) is not found.

use std::collections::{
    BTreeMap,
    BTreeSet,
};

use quote::ToTokens;
use syn::{
    Attribute,
    Item,
    ItemUse,
    UseTree,
    Visibility,
};

/// Where docs.rs serves bunsen's API docs: the page of a registry item is
/// `<DOCS_RS><version>/bunsen/<page>`, where `<version>` is a release, or
/// `latest`.
pub const DOCS_RS: &str = "https://docs.rs/bunsen/";

/// The URL of the item page `page` (from [`ItemPages::page`]) in bunsen's
/// docs for the version `version` on docs.rs.
pub fn docs_rs_url(
    version: &str,
    page: &str,
) -> String {
    format!("{DOCS_RS}{version}/bunsen/{page}")
}

/// What kind of item a path names: the part of its page's file name that
/// rustdoc gives it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ItemKind {
    /// `mod`: its page is `<name>/index.html`.
    Module,
    /// `struct`.
    Struct,
    /// `enum`.
    Enum,
    /// `union`.
    Union,
    /// `trait`.
    Trait,
    /// `trait X = ..;`.
    TraitAlias,
    /// `fn`.
    Function,
    /// `type`.
    TypeAlias,
    /// `macro_rules!` under `#[macro_export]`, documented at the crate root.
    Macro,
    /// `const`.
    Constant,
    /// `static`.
    Static,
}

impl ItemKind {
    /// The page of an item of this kind named `name`, in its module's
    /// directory: `struct.<name>.html`, or `<name>/index.html` for a module.
    pub fn page(
        self,
        name: &str,
    ) -> String {
        let prefix = match self {
            Self::Module => return format!("{name}/index.html"),
            Self::Struct => "struct",
            Self::Enum => "enum",
            Self::Union => "union",
            Self::Trait => "trait",
            Self::TraitAlias => "traitalias",
            Self::Function => "fn",
            Self::TypeAlias => "type",
            Self::Macro => "macro",
            Self::Constant => "constant",
            Self::Static => "static",
        };
        format!("{prefix}.{name}.html")
    }
}

/// How far an item or a `use` is visible, least first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Reach {
    /// Private to its module.
    Private,
    /// `pub(crate)`, `pub(super)`, `pub(in ..)`.
    Restricted,
    /// `pub`.
    Public,
}

impl Reach {
    fn of(vis: &Visibility) -> Self {
        match vis {
            Visibility::Public(_) => Self::Public,
            Visibility::Restricted(_) => Self::Restricted,
            Visibility::Inherited => Self::Private,
        }
    }
}

/// An item defined in a module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Defined {
    kind: ItemKind,
    reach: Reach,
    hidden: bool,
}

/// A `use` in a module: one name (`None` for a glob) and its target path,
/// as written.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Use {
    name: Option<String>,
    target: Vec<String>,
    reach: Reach,
    inline: bool,
}

/// One module's items and `use`s.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Module {
    defined: BTreeMap<String, Vec<Defined>>,
    uses: Vec<Use>,
}

/// An item a path resolved to: where it is defined, its kind, and whether
/// the last step to it was a `#[doc(inline)]` re-export.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Found {
    path: Vec<String>,
    kind: ItemKind,
    inline: bool,
}

/// The modules of the scanned crates, by path from the crate's name.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ItemPages {
    modules: BTreeMap<Vec<String>, Module>,
}

impl ItemPages {
    /// Scans the source `text` of the module at `module` (a crate's name,
    /// then module names), and the inline modules in it.
    ///
    /// # Errors
    /// When `text` doesn't parse.
    pub fn add_file(
        &mut self,
        module: &[String],
        text: &str,
    ) -> Result<(), String> {
        let parsed = syn::parse_file(text).map_err(|e| e.to_string())?;
        self.add_items(module, &parsed.items);
        Ok(())
    }

    fn add_items(
        &mut self,
        module: &[String],
        items: &[Item],
    ) {
        self.modules.entry(module.to_vec()).or_default();
        for item in items {
            let (ident, kind, vis, attrs) = match item {
                Item::Mod(m) => {
                    if let Some((_, inner)) = &m.content {
                        let mut path = module.to_vec();
                        path.push(m.ident.to_string());
                        self.add_items(&path, inner);
                    }
                    (&m.ident, ItemKind::Module, &m.vis, &m.attrs)
                }
                Item::Struct(s) => (&s.ident, ItemKind::Struct, &s.vis, &s.attrs),
                Item::Enum(e) => (&e.ident, ItemKind::Enum, &e.vis, &e.attrs),
                Item::Union(u) => (&u.ident, ItemKind::Union, &u.vis, &u.attrs),
                Item::Trait(t) => (&t.ident, ItemKind::Trait, &t.vis, &t.attrs),
                Item::TraitAlias(t) => (&t.ident, ItemKind::TraitAlias, &t.vis, &t.attrs),
                Item::Fn(f) => (&f.sig.ident, ItemKind::Function, &f.vis, &f.attrs),
                Item::Type(t) => (&t.ident, ItemKind::TypeAlias, &t.vis, &t.attrs),
                Item::Const(c) => (&c.ident, ItemKind::Constant, &c.vis, &c.attrs),
                Item::Static(s) => (&s.ident, ItemKind::Static, &s.vis, &s.attrs),
                Item::Macro(m) => {
                    // An exported macro is the crate root's, and public.
                    if let Some(ident) = &m.ident
                        && m.attrs.iter().any(|a| a.path().is_ident("macro_export"))
                    {
                        self.define(
                            &module[..1],
                            ident,
                            ItemKind::Macro,
                            Reach::Public,
                            &m.attrs,
                        );
                    }
                    continue;
                }
                Item::Use(u) => {
                    self.add_use(module, u);
                    continue;
                }
                _ => continue,
            };
            self.define(module, ident, kind, Reach::of(vis), attrs);
        }
    }

    /// Records the item `ident` in `module`.
    fn define(
        &mut self,
        module: &[String],
        ident: &syn::Ident,
        kind: ItemKind,
        reach: Reach,
        attrs: &[Attribute],
    ) {
        self.modules
            .entry(module.to_vec())
            .or_default()
            .defined
            .entry(ident.to_string())
            .or_default()
            .push(Defined {
                kind,
                reach,
                hidden: doc_flag(attrs, "hidden"),
            });
    }

    /// Records the names the `use` item `item` brings into `module`; none
    /// for a path that opens with `::`, into another crate.
    fn add_use(
        &mut self,
        module: &[String],
        item: &ItemUse,
    ) {
        if item.leading_colon.is_some() {
            return;
        }
        let mut leaves = Vec::new();
        use_leaves(&item.tree, &mut Vec::new(), &mut leaves);
        let reach = Reach::of(&item.vis);
        let inline = doc_flag(&item.attrs, "inline");
        let uses = &mut self.modules.entry(module.to_vec()).or_default().uses;
        uses.extend(leaves.into_iter().map(|(name, target)| Use {
            name,
            target,
            reach,
            inline,
        }));
    }

    /// The page rustdoc gives the item at `path`, relative to its crate's
    /// docs: `blocks/maps/struct.MapResidual2d.html`, or
    /// `blocks/maps/index.html` for a module.
    ///
    /// # Errors
    /// When a segment of `path` names no public module (or, the last, no
    /// public item) where it should.
    pub fn page(
        &self,
        path: &str,
    ) -> Result<String, String> {
        let segments: Vec<String> = path.split("::").map(str::to_string).collect();
        let (krate, rest) = segments.split_first().ok_or("an empty path")?;
        let mut module = vec![krate.clone()];
        if !self.modules.contains_key(&module) {
            return Err(format!("no crate `{krate}` in the sources"));
        }
        if rest.is_empty() {
            return Ok("index.html".to_string());
        }
        // Where rustdoc documents what the path has named so far, below the
        // crate's docs: a module's directory, then the item's page.
        let mut at: Vec<String> = Vec::new();
        let mut step = |module: &[String], name: &String, module_only| {
            let found = self
                .lookup(
                    module,
                    name,
                    module_only,
                    Reach::Public,
                    &mut BTreeSet::new(),
                )
                .ok_or_else(|| {
                    format!(
                        "no public {} `{name}` in `{}`",
                        if module_only { "module" } else { "item" },
                        module.join("::")
                    )
                })?;
            if !found.inline && self.shown(&found.path) {
                at = found.path[1..].to_vec();
            } else {
                at.push(name.clone());
            }
            Ok::<_, String>(found)
        };
        let (last, modules) = rest.split_last().ok_or("an empty path")?;
        for name in modules {
            module = step(&module, name, true)?.path;
        }
        let kind = step(&module, last, false)?.kind;
        let (page_name, dirs) = at.split_last().ok_or("an empty path")?;
        let mut page: String = dirs.iter().map(|d| format!("{d}/")).collect();
        page.push_str(&kind.page(page_name));
        Ok(page)
    }

    /// The item `name` in `module`: one defined there, or brought in by a
    /// `use` (named before glob), each at least as visible as `reach`;
    /// a module only, if `module_only`. `seen` breaks `use` cycles.
    fn lookup(
        &self,
        module: &[String],
        name: &str,
        module_only: bool,
        reach: Reach,
        seen: &mut BTreeSet<(Vec<String>, String)>,
    ) -> Option<Found> {
        if !seen.insert((module.to_vec(), name.to_string())) {
            return None;
        }
        let scan = self.modules.get(module)?;
        let wanted = |kind| !module_only || kind == ItemKind::Module;
        if let Some(defined) = scan.defined.get(name)
            && let Some(d) = defined.iter().find(|d| d.reach >= reach && wanted(d.kind))
        {
            let mut path = module.to_vec();
            path.push(name.to_string());
            return Some(Found {
                path,
                kind: d.kind,
                inline: false,
            });
        }
        for named in [true, false] {
            for u in &scan.uses {
                if u.reach < reach || u.name.is_some() != named {
                    continue;
                }
                if u.name.as_ref().is_some_and(|n| n != name) {
                    continue;
                }
                let Some(target) = self.absolute(module, &u.target) else {
                    continue;
                };
                let found = match target.split_last() {
                    // A named `use`: the item it names, as its module sees it.
                    Some((last, parent)) if u.name.is_some() => {
                        self.lookup(parent, last, module_only, Reach::Private, seen)
                    }
                    // A glob: what the module it names lets out, as visible
                    // as asked for.
                    _ => self.lookup(
                        &target,
                        name,
                        module_only,
                        reach.max(Reach::Restricted),
                        seen,
                    ),
                };
                if let Some(found) = found {
                    return Some(Found {
                        inline: u.inline,
                        ..found
                    });
                }
            }
        }
        None
    }

    /// The path `target`, as a `use` in `module` writes it, from the crate's
    /// name; `None` for a path into another crate.
    fn absolute(
        &self,
        module: &[String],
        target: &[String],
    ) -> Option<Vec<String>> {
        let (first, rest) = target.split_first()?;
        let mut path = match first.as_str() {
            "crate" => module[..1].to_vec(),
            "self" => module.to_vec(),
            "super" => {
                let supers = target.iter().take_while(|s| *s == "super").count();
                if supers >= module.len() {
                    return None;
                }
                let mut path = module[..module.len() - supers].to_vec();
                path.extend(target[supers..].iter().cloned());
                return Some(path);
            }
            _ => {
                let scan = self.modules.get(module)?;
                let local = scan.defined.contains_key(first)
                    || scan.uses.iter().any(|u| u.name.as_ref() == Some(first));
                if !local {
                    return None;
                }
                let mut path = module.to_vec();
                path.push(first.clone());
                path
            }
        };
        path.extend(rest.iter().cloned());
        Some(path)
    }

    /// Whether rustdoc shows the item defined at `path` where it is defined:
    /// it and every module above it are public and not `#[doc(hidden)]`.
    fn shown(
        &self,
        path: &[String],
    ) -> bool {
        (1..path.len()).all(|i| {
            let module_only = i + 1 < path.len();
            self.modules
                .get(&path[..i])
                .and_then(|scan| scan.defined.get(&path[i]))
                .is_some_and(|defined| {
                    defined.iter().any(|d| {
                        d.reach == Reach::Public
                            && !d.hidden
                            && (!module_only || d.kind == ItemKind::Module)
                    })
                })
        })
    }
}

/// Whether `attrs` hold `#[doc(<flag>)]`.
fn doc_flag(
    attrs: &[Attribute],
    flag: &str,
) -> bool {
    attrs.iter().any(|a| {
        a.path().is_ident("doc")
            && a.meta
                .require_list()
                .is_ok_and(|list| list.tokens.to_token_stream().to_string() == flag)
    })
}

/// Each name a `use` tree brings in (`None` for a glob) and its target,
/// below `prefix`. `self` in a group names the prefix itself; `_` is
/// skipped.
fn use_leaves(
    tree: &UseTree,
    prefix: &mut Vec<String>,
    out: &mut Vec<(Option<String>, Vec<String>)>,
) {
    let target = |prefix: &[String], ident: &syn::Ident| {
        let mut target = prefix.to_vec();
        if ident != "self" {
            target.push(ident.to_string());
        }
        target
    };
    match tree {
        UseTree::Path(p) => {
            prefix.push(p.ident.to_string());
            use_leaves(&p.tree, prefix, out);
            prefix.pop();
        }
        UseTree::Name(n) => {
            let target = target(prefix, &n.ident);
            if let Some(name) = target.last() {
                out.push((Some(name.clone()), target));
            }
        }
        UseTree::Rename(r) => {
            if r.rename != "_" {
                out.push((Some(r.rename.to_string()), target(prefix, &r.ident)));
            }
        }
        UseTree::Glob(_) => out.push((None, prefix.clone())),
        UseTree::Group(g) => {
            for tree in &g.items {
                use_leaves(tree, prefix, out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn module(path: &str) -> Vec<String> {
        path.split("::").map(str::to_string).collect()
    }

    fn pages() -> ItemPages {
        let mut pages = ItemPages::default();
        for (path, text) in [
            (
                "bunsen",
                r"
pub mod blocks;
pub mod ops;
mod hidden_impl;
#[doc(hidden)]
pub mod secret;

pub use hidden_impl::{self as hidden_alias, Hidden};
pub use secret::Secret;
pub use ::external::Thing;
",
            ),
            (
                "bunsen::blocks",
                r"
pub mod maps;

pub use maps::kinds::Kind as MapKind;
pub use self::maps::kinds;
",
            ),
            (
                "bunsen::blocks::maps",
                r"
mod residual;
pub mod kinds;

pub use residual::*;
pub use kinds::*;
#[doc(inline)]
pub use kinds::Inlined;
pub(crate) use super::super::ops::helper;
",
            ),
            (
                "bunsen::blocks::maps::residual",
                r"
pub struct MapResidual2d;
pub(crate) fn crate_only() {}
fn private() {}
pub fn residual() {}
pub trait Step {}
pub union Bits { a: u32 }
pub type Alias = u32;
pub const LIMIT: usize = 3;
pub static NAME: u32 = 1;
",
            ),
            (
                "bunsen::blocks::maps::kinds",
                r"
pub enum Kind {}
pub struct Inlined;

#[macro_export]
macro_rules! map_kind { () => {}; }
macro_rules! not_exported { () => {}; }
",
            ),
            (
                "bunsen::ops",
                r"
pub mod inner {
    pub fn op() {}
}
pub fn helper() {}
",
            ),
            ("bunsen::hidden_impl", "pub struct Hidden;\n"),
            ("bunsen::secret", "pub struct Secret;\n"),
        ] {
            pages.add_file(&module(path), text).unwrap();
        }
        pages
    }

    #[test]
    fn test_page() {
        let pages = pages();
        let page = |path: &str| pages.page(path);
        let ok = |path: &str, want: &str| assert_eq!(page(path).as_deref(), Ok(want), "{path}");
        ok("bunsen", "index.html");
        ok("bunsen::blocks", "blocks/index.html");
        ok("bunsen::blocks::maps", "blocks/maps/index.html");
        // Out of sight where defined: documented where re-exported.
        ok(
            "bunsen::blocks::maps::MapResidual2d",
            "blocks/maps/struct.MapResidual2d.html",
        );
        ok(
            "bunsen::blocks::maps::residual",
            "blocks/maps/fn.residual.html",
        );
        ok("bunsen::blocks::maps::Step", "blocks/maps/trait.Step.html");
        ok("bunsen::blocks::maps::Bits", "blocks/maps/union.Bits.html");
        ok("bunsen::blocks::maps::Alias", "blocks/maps/type.Alias.html");
        ok(
            "bunsen::blocks::maps::LIMIT",
            "blocks/maps/constant.LIMIT.html",
        );
        ok("bunsen::blocks::maps::NAME", "blocks/maps/static.NAME.html");
        ok("bunsen::Hidden", "struct.Hidden.html");
        ok("bunsen::hidden_alias", "hidden_alias/index.html");
        ok(
            "bunsen::hidden_alias::Hidden",
            "hidden_alias/struct.Hidden.html",
        );
        ok("bunsen::Secret", "struct.Secret.html");
        // Shown where defined: a re-export is a line, unless inlined.
        ok(
            "bunsen::blocks::maps::Kind",
            "blocks/maps/kinds/enum.Kind.html",
        );
        ok(
            "bunsen::blocks::MapKind",
            "blocks/maps/kinds/enum.Kind.html",
        );
        ok("bunsen::blocks::kinds", "blocks/maps/kinds/index.html");
        ok(
            "bunsen::blocks::kinds::Kind",
            "blocks/maps/kinds/enum.Kind.html",
        );
        ok(
            "bunsen::blocks::maps::Inlined",
            "blocks/maps/struct.Inlined.html",
        );
        ok(
            "bunsen::blocks::maps::kinds::Inlined",
            "blocks/maps/kinds/struct.Inlined.html",
        );
        ok("bunsen::ops::inner::op", "ops/inner/fn.op.html");
        // An exported macro is the crate's.
        ok("bunsen::map_kind", "macro.map_kind.html");

        let err = |path: &str, want: &str| assert_eq!(page(path), Err(want.to_string()), "{path}");
        err(
            "bunsen::blocks::maps::Gone",
            "no public item `Gone` in `bunsen::blocks::maps`",
        );
        err(
            "bunsen::blocks::maps::crate_only",
            "no public item `crate_only` in `bunsen::blocks::maps`",
        );
        err(
            "bunsen::blocks::maps::private",
            "no public item `private` in `bunsen::blocks::maps`",
        );
        err(
            "bunsen::blocks::maps::helper",
            "no public item `helper` in `bunsen::blocks::maps`",
        );
        err(
            "bunsen::blocks::maps::residual::X",
            "no public module `residual` in `bunsen::blocks::maps`",
        );
        err(
            "bunsen::hidden_impl",
            "no public item `hidden_impl` in `bunsen`",
        );
        err(
            "bunsen::not_exported",
            "no public item `not_exported` in `bunsen`",
        );
        err("bunsen::Thing", "no public item `Thing` in `bunsen`");
        err("other::X", "no crate `other` in the sources");
    }

    #[test]
    fn test_use_cycles() {
        let mut pages = ItemPages::default();
        pages
            .add_file(&module("bunsen"), "pub mod a;\npub mod b;\n")
            .unwrap();
        pages
            .add_file(&module("bunsen::a"), "pub use super::b::*;\n")
            .unwrap();
        pages
            .add_file(
                &module("bunsen::b"),
                "pub use super::a::*;\npub struct B;\n",
            )
            .unwrap();
        assert_eq!(pages.page("bunsen::a::B").as_deref(), Ok("b/struct.B.html"));
        assert_eq!(
            pages.page("bunsen::a::Gone"),
            Err("no public item `Gone` in `bunsen::a`".to_string())
        );
    }

    #[test]
    fn test_docs_rs_url() {
        assert_eq!(
            docs_rs_url("latest", "blocks/maps/index.html"),
            "https://docs.rs/bunsen/latest/bunsen/blocks/maps/index.html"
        );
        assert_eq!(
            docs_rs_url("0.47.0", "ops/fn.op.html"),
            "https://docs.rs/bunsen/0.47.0/bunsen/ops/fn.op.html"
        );
    }

    #[test]
    fn test_add_file_errors() {
        assert!(
            ItemPages::default()
                .add_file(&module("bunsen"), "fn (")
                .is_err()
        );
    }
}
