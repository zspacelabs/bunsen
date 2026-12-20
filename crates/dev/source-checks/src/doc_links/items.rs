//! The items whose docs include fragments, found with `syn`: each one's path
//! where it is defined, the fragments its docs include, and the labels they
//! use.
//!
//! A path is the crate's name, the file's module path below `src/`, then any
//! inline modules and the item:
//! `bunsen::blocks::pyramid::fusion::PyramidFusion` for a struct in
//! `src/blocks/pyramid/fusion.rs`. A field or variant is `Type::name`, and so
//! is an `impl` or trait member.

use std::{
    collections::BTreeSet,
    path::{
        Component,
        Path,
        PathBuf,
    },
};

use quote::ToTokens;
use syn::{
    Attribute,
    Expr,
    ExprLit,
    Fields,
    ImplItem,
    Item,
    Lit,
    LitStr,
    Meta,
    TraitItem,
};

use super::doc_comments::{
    INCLUDE_MACRO,
    MarkdownLine,
    MarkdownLines,
};

/// One item's docs, where they include a fragment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ItemDoc {
    /// Its file, for findings.
    pub file: PathBuf,

    /// Its path where it is defined.
    pub path: String,

    /// The fragments its docs include, by id, in order.
    pub includes: Vec<String>,

    /// The labels its own doc lines use.
    pub labels: BTreeSet<String>,
}

/// The module path of the file `file`, a crate's source: the crate's name
/// (its directory's, `-` as `_`), then the directories and stem below
/// `src/` (no stem for `mod`, `lib` and `main`). `None` outside a `src/`
/// directory, or under `src/bin/`.
pub fn module_path(file: &Path) -> Option<Vec<String>> {
    let parts: Vec<String> = file
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => s.to_str().map(str::to_string),
            _ => None,
        })
        .collect();
    let src = parts.iter().rposition(|p| p == "src")?;
    let krate = parts.get(src.checked_sub(1)?)?.replace('-', "_");
    let below = &parts[src + 1..];
    if below.first().is_some_and(|p| p == "bin") {
        return None;
    }
    let (stem, dirs) = below.split_last()?;
    let stem = stem.strip_suffix(".rs")?;
    let mut path = vec![krate];
    path.extend(dirs.iter().cloned());
    if !matches!(stem, "mod" | "lib" | "main") {
        path.push(stem.to_string());
    }
    Some(path)
}

/// Every item doc of the source `text`, the file `file`, that includes a
/// fragment; none if `file` has no module path.
///
/// # Errors
/// When `text` doesn't parse.
pub fn item_docs(
    file: &Path,
    text: &str,
) -> Result<Vec<ItemDoc>, String> {
    let Some(module) = module_path(file) else {
        return Ok(Vec::new());
    };
    let parsed = syn::parse_file(text).map_err(|e| format!("{}: {e}", file.display()))?;
    let mut walk = Walk {
        file: file.to_path_buf(),
        docs: Vec::new(),
    };
    let module = module.join("::");
    walk.record(&module, &parsed.attrs);
    walk.items(&module, &parsed.items);
    Ok(walk.docs)
}

/// A walk over a file's items, and the docs it found.
struct Walk {
    file: PathBuf,
    docs: Vec<ItemDoc>,
}

impl Walk {
    /// Records the item at `path`, if its attributes include a fragment.
    fn record(
        &mut self,
        path: &str,
        attrs: &[Attribute],
    ) {
        let mut includes = Vec::new();
        let mut labels = BTreeSet::new();
        let mut markdown = MarkdownLines::default();
        for attr in attrs {
            let Meta::NameValue(pair) = &attr.meta else {
                continue;
            };
            if !pair.path.is_ident("doc") {
                continue;
            }
            match &pair.value {
                Expr::Lit(ExprLit {
                    lit: Lit::Str(text),
                    ..
                }) => {
                    for line in text.value().lines() {
                        if let MarkdownLine::Text(found) = markdown.scan(line.trim_start()) {
                            labels.extend(found);
                        }
                    }
                }
                Expr::Macro(call) => {
                    let name = call.mac.path.to_token_stream().to_string().replace(' ', "");
                    if format!("{name}!") == INCLUDE_MACRO
                        && let Ok(id) = call.mac.parse_body::<LitStr>()
                    {
                        includes.push(id.value());
                    }
                }
                _ => {}
            }
        }
        if !includes.is_empty() {
            self.docs.push(ItemDoc {
                file: self.file.clone(),
                path: path.to_string(),
                includes,
                labels,
            });
        }
    }

    /// Records `items`, in the module `module`, and what they hold.
    fn items(
        &mut self,
        module: &str,
        items: &[Item],
    ) {
        for item in items {
            match item {
                Item::Mod(m) => {
                    let path = format!("{module}::{}", m.ident);
                    self.record(&path, &m.attrs);
                    if let Some((_, items)) = &m.content {
                        self.items(&path, items);
                    }
                }
                Item::Struct(s) => {
                    let path = format!("{module}::{}", s.ident);
                    self.record(&path, &s.attrs);
                    self.fields(&path, &s.fields);
                }
                Item::Union(u) => {
                    let path = format!("{module}::{}", u.ident);
                    self.record(&path, &u.attrs);
                    for field in &u.fields.named {
                        if let Some(ident) = &field.ident {
                            self.record(&format!("{path}::{ident}"), &field.attrs);
                        }
                    }
                }
                Item::Enum(e) => {
                    let path = format!("{module}::{}", e.ident);
                    self.record(&path, &e.attrs);
                    for variant in &e.variants {
                        let variant_path = format!("{path}::{}", variant.ident);
                        self.record(&variant_path, &variant.attrs);
                        self.fields(&variant_path, &variant.fields);
                    }
                }
                Item::Trait(t) => {
                    let path = format!("{module}::{}", t.ident);
                    self.record(&path, &t.attrs);
                    for member in &t.items {
                        let (ident, attrs) = match member {
                            TraitItem::Fn(f) => (&f.sig.ident, &f.attrs),
                            TraitItem::Const(c) => (&c.ident, &c.attrs),
                            TraitItem::Type(t) => (&t.ident, &t.attrs),
                            _ => continue,
                        };
                        self.record(&format!("{path}::{ident}"), attrs);
                    }
                }
                Item::Impl(imp) => {
                    let owner = match &*imp.self_ty {
                        syn::Type::Path(p) => p.path.segments.last().map(|s| s.ident.to_string()),
                        _ => None,
                    };
                    let Some(owner) = owner else {
                        continue;
                    };
                    for member in &imp.items {
                        let (ident, attrs) = match member {
                            ImplItem::Fn(f) => (&f.sig.ident, &f.attrs),
                            ImplItem::Const(c) => (&c.ident, &c.attrs),
                            ImplItem::Type(t) => (&t.ident, &t.attrs),
                            _ => continue,
                        };
                        self.record(&format!("{module}::{owner}::{ident}"), attrs);
                    }
                }
                Item::Fn(f) => self.record(&format!("{module}::{}", f.sig.ident), &f.attrs),
                Item::Const(c) => self.record(&format!("{module}::{}", c.ident), &c.attrs),
                Item::Static(s) => self.record(&format!("{module}::{}", s.ident), &s.attrs),
                Item::Type(t) => self.record(&format!("{module}::{}", t.ident), &t.attrs),
                Item::Macro(m) => {
                    if let Some(ident) = &m.ident {
                        self.record(&format!("{module}::{ident}"), &m.attrs);
                    }
                }
                _ => {}
            }
        }
    }

    /// Records the named fields of the type at `path`.
    fn fields(
        &mut self,
        path: &str,
        fields: &Fields,
    ) {
        for field in fields {
            if let Some(ident) = &field.ident {
                self.record(&format!("{path}::{ident}"), &field.attrs);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_module_path() {
        let path = |p: &str| module_path(Path::new(p)).map(|m| m.join("::"));
        assert_eq!(
            path("crates/public/bunsen/src/lib.rs").as_deref(),
            Some("bunsen")
        );
        assert_eq!(
            path("crates/public/bunsen/src/blocks/maps/mod.rs").as_deref(),
            Some("bunsen::blocks::maps")
        );
        assert_eq!(
            path("crates/public/bunsen-errors/src/kind.rs").as_deref(),
            Some("bunsen_errors::kind")
        );
        assert_eq!(path("crates/public/bunsen-tool/src/bin/x.rs"), None);
        assert_eq!(path("crates/public/bunsen/benches/drop_block.rs"), None);
    }

    #[test]
    fn test_item_docs() {
        let text = r#"
//! The pyramid.
#![doc = architecture_doc!("pyramid_fusion/summary")]
#![doc = architecture_doc!("pyramid_fusion/passes")]

/// A fusion.
#[doc = architecture_doc!("pyramid_fusion/summary")]
///
/// See [Pyramid fusion][mp:pyramid_fusion], not `[x][mp:code]`.
///
/// ```text
/// [y][mp:fenced]
/// ```
pub struct PyramidFusion {
    /// A field.
    #[doc = architecture_doc!("f/field")]
    pub levels: usize,
}

/// Not an include.
#[doc = include_str!("other.md")]
#[doc = "[z][ref:z]"]
pub fn plain() {}

impl PyramidFusion {
    #[doc = architecture_doc!("f/method")]
    pub fn run() {}
}

pub mod inline {
    pub enum Kind {
        #[doc = architecture_doc!("f/variant")]
        Variant,
    }
}
"#;
        let docs = item_docs(
            Path::new("crates/public/bunsen/src/blocks/pyramid/mod.rs"),
            text,
        )
        .unwrap();
        let got: Vec<(&str, Vec<&str>, Vec<&str>)> = docs
            .iter()
            .map(|d| {
                (
                    d.path.as_str(),
                    d.includes.iter().map(String::as_str).collect(),
                    d.labels.iter().map(String::as_str).collect(),
                )
            })
            .collect();
        assert_eq!(
            got,
            [
                (
                    "bunsen::blocks::pyramid",
                    vec!["pyramid_fusion/summary", "pyramid_fusion/passes"],
                    vec![],
                ),
                (
                    "bunsen::blocks::pyramid::PyramidFusion",
                    vec!["pyramid_fusion/summary"],
                    vec!["mp:pyramid_fusion"],
                ),
                (
                    "bunsen::blocks::pyramid::PyramidFusion::levels",
                    vec!["f/field"],
                    vec![],
                ),
                (
                    "bunsen::blocks::pyramid::PyramidFusion::run",
                    vec!["f/method"],
                    vec![],
                ),
                (
                    "bunsen::blocks::pyramid::inline::Kind::Variant",
                    vec!["f/variant"],
                    vec![],
                ),
            ]
        );
        assert!(
            item_docs(Path::new("crates/public/bunsen/src/x.rs"), "fn (")
                .unwrap_err()
                .starts_with("crates/public/bunsen/src/x.rs: ")
        );
    }
}
