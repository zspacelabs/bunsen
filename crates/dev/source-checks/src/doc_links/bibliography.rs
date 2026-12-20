//! The bibliography, `references.toml`.

use std::{
    collections::{
        BTreeMap,
        BTreeSet,
    },
    fs,
    path::Path,
};

use serde::Deserialize;

/// One work.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reference {
    /// Its authors, as the book prints them.
    pub authors: String,

    /// Its year.
    pub year: u32,

    /// Its title.
    pub title: String,

    /// Where it appeared.
    pub venue: String,

    /// Where to read it.
    pub url: String,
}

/// The bibliography: each work by key, and the keys in file order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bibliography {
    /// Each work, by key.
    pub references: BTreeMap<String, Reference>,

    /// The keys, in file order.
    pub order: Vec<String>,
}

impl Bibliography {
    /// Reads the bibliography at `path`.
    ///
    /// # Errors
    /// When it can't be read, or isn't a table of works.
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Parses a bibliography.
    ///
    /// # Errors
    /// When `text` isn't a table of works.
    pub fn parse(text: &str) -> Result<Self, String> {
        let references = toml::from_str(text).map_err(|e| e.to_string())?;
        Ok(Self {
            references,
            order: table_headers(text),
        })
    }

    /// The URL of the work `key`, if there is one.
    pub fn url(
        &self,
        key: &str,
    ) -> Option<&str> {
        self.references.get(key).map(|r| r.url.as_str())
    }

    /// What is wrong with the file itself: a key out of order, a URL under
    /// two keys, and a work no one cites (`cited`: every key cited anywhere).
    pub fn findings(
        &self,
        cited: &BTreeSet<String>,
    ) -> Vec<String> {
        let mut findings = Vec::new();
        for pair in self.order.windows(2) {
            if pair[0] >= pair[1] {
                findings.push(format!(
                    "`{}` is out of order: it follows `{}`",
                    pair[1], pair[0]
                ));
            }
        }
        let mut by_url: BTreeMap<&str, &str> = BTreeMap::new();
        for (key, reference) in &self.references {
            if let Some(first) = by_url.insert(&reference.url, key) {
                findings.push(format!("`{first}` and `{key}` share {}", reference.url));
            }
        }
        for key in self.references.keys() {
            if !cited.contains(key) {
                findings.push(format!("`{key}` is cited nowhere"));
            }
        }
        findings
    }
}

/// The `[key]` table headers of a TOML file, in file order.
pub fn table_headers(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|line| line.strip_prefix('[')?.strip_suffix(']'))
        .filter(|key| !key.starts_with('['))
        .map(str::to_string)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const TWO: &str = r#"
[b2020]
authors = "B"
year = 2020
title = "Bee"
venue = "V"
url = "https://b"

[a2019]
authors = "A"
year = 2019
title = "Ay"
venue = "V"
url = "https://b"
"#;

    #[test]
    fn test_findings() {
        let bibliography = Bibliography::parse(TWO).unwrap();
        assert_eq!(bibliography.order, ["b2020", "a2019"]);
        assert_eq!(bibliography.url("a2019"), Some("https://b"));
        let cited = BTreeSet::from(["a2019".to_string()]);
        assert_eq!(
            bibliography.findings(&cited),
            [
                "`a2019` is out of order: it follows `b2020`",
                "`a2019` and `b2020` share https://b",
                "`b2020` is cited nowhere",
            ]
        );
    }

    #[test]
    fn test_parse_refuses_unknown_fields() {
        let err = Bibliography::parse("[a]\nauthors = \"A\"\nyear = 1\ntitle = \"T\"\nvenue = \"V\"\nurl = \"u\"\nnote = \"n\"\n")
            .unwrap_err();
        assert!(err.contains("unknown field `note`"), "{err}");
    }
}
