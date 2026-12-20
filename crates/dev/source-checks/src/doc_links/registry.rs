//! The concept registry, `concepts.toml`, and the book's pages it points
//! into.

use std::{
    collections::{
        BTreeMap,
        BTreeSet,
    },
    fs,
    path::Path,
};

use serde::Deserialize;

use super::bibliography::{
    Bibliography,
    table_headers,
};

/// The pages that are no concept's: the overview and the references.
pub const UNREGISTERED_PAGES: [&str; 2] = ["index", "references"];

/// One concept: a page of the book, and the code that realises it.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Concept {
    /// Its page: `pages/<page>.html`.
    pub page: String,

    /// Its key citations: keys of the bibliography.
    pub cites: Vec<String>,

    /// The bunsen items that realise it, as paths from the crate
    /// (`bunsen::blocks::maps::MapResidual2d`); a module is an item.
    pub items: Vec<String>,
}

/// The registry: each concept by id, and the ids in file order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Registry {
    /// Each concept, by id.
    pub concepts: BTreeMap<String, Concept>,

    /// The ids, in file order (the book's page order).
    pub order: Vec<String>,
}

impl Registry {
    /// Reads the registry at `path`.
    ///
    /// # Errors
    /// When it can't be read, or isn't a table of concepts.
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Parses a registry.
    ///
    /// # Errors
    /// When `text` isn't a table of concepts.
    pub fn parse(text: &str) -> Result<Self, String> {
        let concepts = toml::from_str(text).map_err(|e| e.to_string())?;
        Ok(Self {
            concepts,
            order: table_headers(text),
        })
    }

    /// What is wrong with the registry: an id that isn't `snake_case`, a
    /// page the book lacks, a citation the bibliography lacks, an item that
    /// isn't a `bunsen::` path, or one listed twice; and a page (but the
    /// [`UNREGISTERED_PAGES`]) no concept names.
    pub fn findings(
        &self,
        pages: &Pages,
        bibliography: &Bibliography,
    ) -> Vec<String> {
        let mut findings = Vec::new();
        let named: BTreeSet<&str> = self.concepts.values().map(|c| c.page.as_str()).collect();
        for page in pages.anchors.keys() {
            if !named.contains(page.as_str()) && !UNREGISTERED_PAGES.contains(&page.as_str()) {
                findings.push(format!("page `{page}`: no concept names it"));
            }
        }
        for id in &self.order {
            let concept = &self.concepts[id];
            if !is_snake_case(id) {
                findings.push(format!("`{id}`: the id is not snake_case"));
            }
            if !pages.anchors.contains_key(&concept.page) {
                findings.push(format!("`{id}`: no page `{}`", concept.page));
            }
            for key in &concept.cites {
                if bibliography.url(key).is_none() {
                    findings.push(format!("`{id}`: cites `{key}`, not in the bibliography"));
                }
            }
            let mut seen = BTreeSet::new();
            for item in &concept.items {
                if !is_bunsen_path(item) {
                    findings.push(format!("`{id}`: `{item}` is not a `bunsen::` path"));
                }
                if !seen.insert(item) {
                    findings.push(format!("`{id}`: `{item}` is listed twice"));
                }
            }
        }
        findings
    }

    /// Every bibliography key the registry cites.
    pub fn cited(&self) -> BTreeSet<String> {
        self.concepts
            .values()
            .flat_map(|c| c.cites.iter().cloned())
            .collect()
    }
}

/// The book's pages: their anchors, the works they cite, and the fragments
/// they take in.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Pages {
    /// Each page's `id` anchors, by slug.
    pub anchors: BTreeMap<String, BTreeSet<String>>,

    /// Every key a page cites, by `{{cite:key[,key]}}`.
    pub cited: BTreeSet<String>,

    /// Each fragment a page takes in by `{{frag:<concept>/<section>}}`, by
    /// id, and the slugs of the pages that do.
    pub fragments: BTreeMap<String, BTreeSet<String>>,
}

impl Pages {
    /// Reads every `<slug>.html` in `dir`.
    ///
    /// # Errors
    /// When the directory or a page can't be read.
    pub fn load(dir: &Path) -> Result<Self, String> {
        let mut pages = Self::default();
        let entries = fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        for entry in entries {
            let path = entry.map_err(|e| format!("{}: {e}", dir.display()))?.path();
            if path.extension().is_some_and(|e| e == "html")
                && let Some(slug) = path.file_stem().and_then(|s| s.to_str())
            {
                let text =
                    fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                pages.add(slug, &text);
            }
        }
        Ok(pages)
    }

    /// Adds the page `slug`, its source `text`.
    pub fn add(
        &mut self,
        slug: &str,
        text: &str,
    ) {
        self.anchors
            .insert(slug.to_string(), delimited(text, "id=\"", "\"").collect());
        for list in delimited(text, "{{cite:", "}}") {
            self.cited
                .extend(list.split(',').map(|k| k.trim().to_string()));
        }
        for id in delimited(text, "{{frag:", "}}") {
            self.fragments
                .entry(id.trim().to_string())
                .or_default()
                .insert(slug.to_string());
        }
    }
}

/// Every run of text between `open` and the next `close`.
fn delimited<'a>(
    text: &'a str,
    open: &'a str,
    close: &'a str,
) -> impl Iterator<Item = String> + 'a {
    text.split(open)
        .skip(1)
        .filter_map(move |rest| rest.split_once(close).map(|(inner, _)| inner.to_string()))
}

/// Whether `id` is `snake_case`: lowercase ASCII, digits and `_`, opening
/// with a letter.
pub fn is_snake_case(id: &str) -> bool {
    id.starts_with(|c: char| c.is_ascii_lowercase())
        && id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

/// Whether `path` is a path into bunsen: `bunsen::` and identifiers.
fn is_bunsen_path(path: &str) -> bool {
    let mut segments = path.split("::");
    segments.next() == Some("bunsen")
        && segments.clone().next().is_some()
        && segments.all(|s| {
            s.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
                && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pages() {
        let mut pages = Pages::default();
        pages.add(
            "c-residual",
            "<h2 id=\"geometry\">G</h2>x{{cite:he2016, he2016id}} <p id=\"roots\">{{cite:veit2016}}\n{{frag:residual_unit/summary}}",
        );
        pages.add(
            "c-units",
            "{{frag:residual_unit/summary}}{{frag:units/kinds}}",
        );
        assert_eq!(
            pages.anchors["c-residual"],
            BTreeSet::from(["geometry".to_string(), "roots".to_string()])
        );
        assert_eq!(
            pages.cited,
            BTreeSet::from(["he2016", "he2016id", "veit2016"].map(String::from))
        );
        assert_eq!(
            pages.fragments,
            BTreeMap::from([
                (
                    "residual_unit/summary".to_string(),
                    BTreeSet::from(["c-residual", "c-units"].map(String::from))
                ),
                (
                    "units/kinds".to_string(),
                    BTreeSet::from(["c-units".to_string()])
                ),
            ])
        );
    }

    #[test]
    fn test_findings() {
        let mut pages = Pages::default();
        pages.add("c-residual", "");
        pages.add("c-orphan", "");
        pages.add("index", "");
        let bibliography = Bibliography::parse(
            "[he2016]\nauthors = \"K\"\nyear = 2016\ntitle = \"T\"\nvenue = \"V\"\nurl = \"u\"\n",
        )
        .unwrap();
        let registry = Registry::parse(
            r#"
[residual_unit]
page = "c-residual"
cites = ["he2016"]
items = ["bunsen::blocks::maps::MapResidual2d"]

[Bad-Id]
page = "c-gone"
cites = ["nobody1999"]
items = ["crate::x", "bunsen", "bunsen::a", "bunsen::a"]
"#,
        )
        .unwrap();
        assert_eq!(registry.order, ["residual_unit", "Bad-Id"]);
        assert_eq!(
            registry.findings(&pages, &bibliography),
            [
                "page `c-orphan`: no concept names it",
                "`Bad-Id`: the id is not snake_case",
                "`Bad-Id`: no page `c-gone`",
                "`Bad-Id`: cites `nobody1999`, not in the bibliography",
                "`Bad-Id`: `crate::x` is not a `bunsen::` path",
                "`Bad-Id`: `bunsen` is not a `bunsen::` path",
                "`Bad-Id`: `bunsen::a` is listed twice",
            ]
        );
        assert_eq!(
            registry.cited(),
            BTreeSet::from(["he2016", "nobody1999"].map(String::from))
        );
    }
}
