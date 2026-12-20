//! The architecture fragments: the Markdown that bunsen's docs include and
//! the book renders, one file per section of a concept's page.
//!
//! The tree is `crates/public/bunsen/doc/architecture/` by default: a
//! directory per concept of the registry, a file per section,
//! `<concept>/<section>.md`, whose id is `<concept>/<section>`. `summary.md`
//! is the concept's opening, with no heading; every other section opens
//! with its own `###` heading (its level under an item's `## Architecture`)
//! and holds none above it. Its file name is the section's anchor on the
//! page. A fragment uses labels as a doc comment does, and defines none:
//! each doc comment that includes it holds their definitions. A book page
//! includes it too, by `{{frag:<concept>/<section>}}`, and the book takes in
//! its HTML ([`render`](super::render)).
//!
//! Which items include which fragments ([`Fragments::extent_findings`]):
//! the registry's first item for a concept, its home, includes the summary
//! and every section; any other of its items includes the summary alone, and
//! links the concept's page (`[mp:<concept>]`) for the rest.
//!
//! A fragment shows a figure as a Markdown image, `![..][fig:<name>]`. The
//! figure is `fig/<name>.svg` in the tree, written by the book's generators
//! (`book/modelopedia/figures.py`); a doc comment that includes the fragment
//! embeds it ([`EMBED_MACRO`](super::doc_comments::EMBED_MACRO)), and the
//! book inlines it. A figure sits in a section, never the summary: the home
//! item alone includes the sections, so each figure is embedded once.

use std::{
    collections::{
        BTreeMap,
        BTreeSet,
    },
    fs,
    path::{
        Path,
        PathBuf,
    },
};

use super::{
    doc_comments::{
        FIGURE_PREFIX,
        LabelUse,
        MarkdownLine,
        MarkdownLines,
    },
    items::ItemDoc,
    registry::{
        Registry,
        is_snake_case,
    },
};

/// The section that opens a concept, with no heading of its own.
pub const SUMMARY: &str = "summary";

/// The tree's path in its crate, as `architecture_doc!` and a figure's
/// embed name it.
pub const CRATE_TREE: &str = "doc/architecture";

/// The tree's directory of figures, `<name>.svg` each.
pub const FIGURES: &str = "fig";

/// One fragment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fragment {
    /// Its file, for findings.
    pub path: PathBuf,

    /// Its Markdown.
    pub text: String,
}

impl Fragment {
    /// Every label use in it, by line from 1.
    pub fn uses(&self) -> Vec<LabelUse> {
        let mut markdown = MarkdownLines::default();
        let mut uses = Vec::new();
        for (n, line) in self.text.lines().enumerate() {
            if let MarkdownLine::Text(labels) = markdown.scan(line) {
                uses.extend(
                    labels
                        .into_iter()
                        .map(|label| LabelUse { label, line: n + 1 }),
                );
            }
        }
        uses
    }

    /// What is wrong with it as the section `section`: a heading out of
    /// place, a definition of a label, or no text at all.
    fn findings(
        &self,
        section: &str,
    ) -> Vec<String> {
        let path = self.path.display();
        let mut findings = Vec::new();
        let mut markdown = MarkdownLines::default();
        for (n, line) in self.text.lines().enumerate() {
            let line_no = n + 1;
            let level = heading_level(line);
            if line_no == 1 && section != SUMMARY && level != Some(3) {
                findings.push(format!("{path}:1: a section opens with its `###` heading"));
            }
            match markdown.scan(line) {
                MarkdownLine::Definition(label) => findings.push(format!(
                    "{path}:{line_no}: defines `[{label}]`; the doc comments that include it hold the definitions"
                )),
                MarkdownLine::Text(labels) if section == SUMMARY => {
                    if level.is_some() {
                        findings.push(format!(
                            "{path}:{line_no}: a heading in `{SUMMARY}`, which has none"
                        ));
                    }
                    for label in labels.iter().filter(|l| l.starts_with(FIGURE_PREFIX)) {
                        findings.push(format!(
                            "{path}:{line_no}: `[{label}]` in `{SUMMARY}`, which every item of the concept includes; a figure goes in a section, which its home item alone includes"
                        ));
                    }
                }
                MarkdownLine::Text(_) if line_no > 1 => match level {
                    Some(3) => findings.push(format!(
                        "{path}:{line_no}: a second `###` heading; a section has one, on its first line"
                    )),
                    Some(level) if level < 3 => findings.push(format!(
                        "{path}:{line_no}: a heading above `###`, a section's own level"
                    )),
                    _ => {}
                },
                MarkdownLine::Text(_) | MarkdownLine::Code => {}
            }
        }
        if self.text.trim().is_empty() {
            findings.push(format!("{path}: empty"));
        }
        findings
    }
}

/// The fragment tree: each fragment by id, each figure by name, and the
/// files in it that are neither.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Fragments {
    /// The tree's root, for findings.
    pub root: PathBuf,

    /// Each fragment, by id: `<concept>/<section>`.
    pub by_id: BTreeMap<String, Fragment>,

    /// The `.md` files that aren't `<concept>/<section>.md`.
    pub misplaced: Vec<PathBuf>,

    /// Each figure's file, by name: `fig/<name>.svg`.
    pub figures: BTreeMap<String, PathBuf>,

    /// The files in `fig/` that aren't `<name>.svg`, `<name>` snake case.
    pub misplaced_figures: Vec<PathBuf>,
}

impl Fragments {
    /// Reads the tree at `root`: none, if there is no `root`. Outside
    /// `fig/`, only `.md` files are read; in it, every file is a figure, or
    /// out of place.
    ///
    /// # Errors
    /// When a directory or a fragment can't be read.
    pub fn load(root: &Path) -> Result<Self, String> {
        let mut fragments = Self {
            root: root.to_path_buf(),
            ..Self::default()
        };
        if root.exists() {
            fragments.load_dir(root, root)?;
        }
        Ok(fragments)
    }

    /// Reads `dir`, the tree's figures.
    fn load_figures(
        &mut self,
        dir: &Path,
    ) -> Result<(), String> {
        let entries = fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        for entry in entries {
            let path = entry.map_err(|e| format!("{}: {e}", dir.display()))?.path();
            let name = path
                .file_stem()
                .and_then(|n| n.to_str())
                .filter(|n| is_snake_case(n));
            match name {
                Some(name) if path.is_file() && path.extension().is_some_and(|e| e == "svg") => {
                    self.figures.insert(name.to_string(), path);
                }
                _ => self.misplaced_figures.push(path),
            }
        }
        self.misplaced_figures.sort();
        Ok(())
    }

    fn load_dir(
        &mut self,
        root: &Path,
        dir: &Path,
    ) -> Result<(), String> {
        let entries = fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut paths = Vec::new();
        for entry in entries {
            paths.push(entry.map_err(|e| format!("{}: {e}", dir.display()))?.path());
        }
        paths.sort();
        for path in paths {
            if dir == root && path.file_name().is_some_and(|n| n == FIGURES) {
                self.load_figures(&path)?;
                continue;
            }
            if path.is_dir() {
                self.load_dir(root, &path)?;
                continue;
            }
            if path.extension().is_none_or(|e| e != "md") {
                continue;
            }
            let rel = path.strip_prefix(root).unwrap_or(&path).with_extension("");
            let segments: Vec<&str> = rel.iter().filter_map(|s| s.to_str()).collect();
            if let [concept, section] = segments.as_slice() {
                let text =
                    fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                self.add(&format!("{concept}/{section}"), path.clone(), &text);
            } else {
                self.misplaced.push(path);
            }
        }
        Ok(())
    }

    /// Adds the fragment `id`, from the file `path`.
    pub fn add(
        &mut self,
        id: &str,
        path: PathBuf,
        text: &str,
    ) {
        self.by_id.insert(
            id.to_string(),
            Fragment {
                path,
                text: text.to_string(),
            },
        );
    }

    /// Whether there is a fragment `id`.
    pub fn contains(
        &self,
        id: &str,
    ) -> bool {
        self.by_id.contains_key(id)
    }

    /// Whether `section` of `concept` is a fragment that is a page section,
    /// with an anchor: any but the summary.
    pub fn has_section(
        &self,
        concept: &str,
        section: &str,
    ) -> bool {
        section != SUMMARY && self.contains(&format!("{concept}/{section}"))
    }

    /// The path, in its crate, of the figure `name`'s file, if there is one:
    /// what its embed names.
    pub fn figure(
        &self,
        name: &str,
    ) -> Option<String> {
        self.figures
            .contains_key(name)
            .then(|| format!("{CRATE_TREE}/{FIGURES}/{name}.svg"))
    }

    /// The labels the fragment `id` uses (none, if there is no such
    /// fragment).
    pub fn labels(
        &self,
        id: &str,
    ) -> Vec<String> {
        self.by_id
            .get(id)
            .map(|f| f.uses().into_iter().map(|u| u.label).collect())
            .unwrap_or_default()
    }

    /// The ids of `concept`'s fragments.
    pub fn of_concept<'a>(
        &'a self,
        concept: &'a str,
    ) -> impl Iterator<Item = &'a str> + 'a {
        self.by_id
            .keys()
            .filter(move |id| id.split_once('/').is_some_and(|(c, _)| c == concept))
            .map(String::as_str)
    }

    /// What is wrong with the tree: a file out of place, a fragment whose
    /// concept the registry lacks, a name that isn't one, a heading out of
    /// place, a definition, a figure in a summary, a label `resolve` doesn't
    /// know (a figure with no file), a concept with sections and no summary;
    /// a fragment no doc comment or page includes (`included`: every id
    /// included anywhere); and a figure no fragment uses.
    pub fn findings(
        &self,
        registry: &Registry,
        resolve: impl Fn(&str) -> Option<String>,
        included: &BTreeSet<String>,
    ) -> Vec<String> {
        let mut findings = Vec::new();
        for path in &self.misplaced {
            findings.push(format!(
                "{}: not a fragment: `<concept>/<section>.md`",
                path.display()
            ));
        }
        for path in &self.misplaced_figures {
            findings.push(format!(
                "{}: not a figure: `{FIGURES}/<name>.svg`, `<name>` lowercase ASCII, digits and `_`",
                path.display()
            ));
        }
        let mut summarised = BTreeMap::new();
        let mut shown = BTreeSet::new();
        for (id, fragment) in &self.by_id {
            let path = fragment.path.display();
            let (concept, section) = id.split_once('/').expect("a fragment id has a `/`");
            if !registry.concepts.contains_key(concept) {
                findings.push(format!("{path}: no concept `{concept}` in the registry"));
            }
            if !is_snake_case(concept) || !is_section_name(section) {
                findings.push(format!(
                    "{path}: `{id}` is not `<concept>/<section>`, each lowercase ASCII, digits, `_` and `-`"
                ));
            }
            *summarised.entry(concept).or_insert(false) |= section == SUMMARY;
            findings.extend(fragment.findings(section));
            for used in fragment.uses() {
                let figure = used.label.strip_prefix(FIGURE_PREFIX);
                if let Some(name) = figure {
                    shown.insert(name.to_string());
                }
                if resolve(&used.label).is_some() {
                    continue;
                }
                findings.push(match figure {
                    Some(name) => format!(
                        "{path}:{}: `[{}]`, and there is no `{}`",
                        used.line,
                        used.label,
                        self.root
                            .join(FIGURES)
                            .join(format!("{name}.svg"))
                            .display()
                    ),
                    None => format!(
                        "{path}:{}: `[{}]` names no concept, section or work",
                        used.line, used.label
                    ),
                });
            }
            if !included.contains(id) {
                findings.push(format!("{path}: nothing includes `{id}`"));
            }
        }
        for (concept, summarised) in summarised {
            if !summarised {
                findings.push(format!("`{concept}`: fragments, but no `{SUMMARY}.md`"));
            }
        }
        for (name, path) in &self.figures {
            if !shown.contains(name) {
                findings.push(format!(
                    "{}: no fragment shows `[{FIGURE_PREFIX}{name}]`",
                    path.display()
                ));
            }
        }
        findings
    }

    /// What breaks the rule of which items include which fragments, over
    /// `docs`, every item doc that includes one: an item that isn't one of
    /// the concept's registry items; one that isn't its home and includes a
    /// section, or the summary with no link to the concept's page; and a
    /// fragment the home item doesn't include.
    pub fn extent_findings(
        &self,
        registry: &Registry,
        docs: &[ItemDoc],
    ) -> Vec<String> {
        let mut findings = Vec::new();
        for doc in docs {
            for id in &doc.includes {
                let Some((concept, section)) = id.split_once('/') else {
                    continue;
                };
                let Some(entry) = registry.concepts.get(concept) else {
                    continue;
                };
                if !self.contains(id) {
                    continue;
                }
                let where_ = format!("{}: `{}`", doc.file.display(), doc.path);
                match entry.items.iter().position(|item| names_item(item, &doc.path)) {
                    None => findings.push(format!(
                        "{where_} includes `{id}`, but isn't one of `{concept}`'s registry items"
                    )),
                    Some(0) => {}
                    Some(_) if section != SUMMARY => findings.push(format!(
                        "{where_} includes `{id}`: only `{concept}`'s home item, `{}`, includes its sections",
                        entry.items[0]
                    )),
                    Some(_) => {
                        let prefix = format!("mp:{concept}/");
                        if !doc
                            .labels
                            .iter()
                            .any(|l| l.strip_prefix("mp:") == Some(concept) || l.starts_with(&prefix))
                        {
                            findings.push(format!(
                                "{where_} includes `{id}`, and links no `[mp:{concept}]` for the rest"
                            ));
                        }
                    }
                }
            }
        }
        for id in &registry.order {
            let Some(home) = registry.concepts[id].items.first() else {
                continue;
            };
            let included: BTreeSet<&str> = docs
                .iter()
                .filter(|doc| names_item(home, &doc.path))
                .flat_map(|doc| doc.includes.iter().map(String::as_str))
                .collect();
            for fragment in self.of_concept(id) {
                if !included.contains(fragment) {
                    findings.push(format!(
                        "`{id}`: its home item, `{home}`, doesn't include `{fragment}`"
                    ));
                }
            }
        }
        findings
    }
}

/// Whether `name` is a section's name: lowercase ASCII, digits, `_` and `-`,
/// opening with a letter.
pub fn is_section_name(name: &str) -> bool {
    name.starts_with(|c: char| c.is_ascii_lowercase())
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || "_-".contains(c))
}

/// Whether the registry item `item` (a public path) names the item at the
/// path `path` (where it is defined): the same path, or the same name
/// re-exported from a module above it.
pub fn names_item(
    item: &str,
    path: &str,
) -> bool {
    if item == path {
        return true;
    }
    let (Some((item_parent, item_name)), Some((parent, name))) =
        (item.rsplit_once("::"), path.rsplit_once("::"))
    else {
        return false;
    };
    item_name == name
        && parent
            .strip_prefix(item_parent)
            .is_some_and(|rest| rest.starts_with("::"))
}

/// An ATX heading's level, if the Markdown line is one.
fn heading_level(line: &str) -> Option<usize> {
    let indent = line.len() - line.trim_start_matches(' ').len();
    if indent > 3 {
        return None;
    }
    let rest = &line[indent..];
    let level = rest.len() - rest.trim_start_matches('#').len();
    let after = &rest[level..];
    ((1..=6).contains(&level) && (after.is_empty() || after.starts_with([' ', '\t'])))
        .then_some(level)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn registry() -> Registry {
        Registry::parse(
            r#"
[pyramid_fusion]
page = "d-pyramid"
cites = []
items = ["bunsen::blocks::pyramid", "bunsen::blocks::pyramid::PyramidFusion"]
"#,
        )
        .unwrap()
    }

    fn fragments(files: &[(&str, &str)]) -> Fragments {
        let mut fragments = Fragments::default();
        for (id, text) in files {
            fragments.add(id, PathBuf::from(format!("a/{id}.md")), text);
        }
        fragments
    }

    fn doc(
        path: &str,
        includes: &[&str],
        labels: &[&str],
    ) -> ItemDoc {
        ItemDoc {
            file: PathBuf::from("x.rs"),
            path: path.to_string(),
            includes: includes.iter().map(|s| s.to_string()).collect(),
            labels: labels.iter().map(|s| s.to_string()).collect(),
        }
    }

    #[test]
    fn test_load() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("testdata/doc_links/crates/bunsen/doc/architecture");
        let fragments = Fragments::load(&root).unwrap();
        assert!(fragments.contains("pyramid_fusion/summary"));
        assert!(fragments.has_section("pyramid_fusion", "passes"));
        assert!(!fragments.has_section("pyramid_fusion", "summary"));
        assert_eq!(
            fragments.misplaced,
            [root.join("stray.md")],
            "{:?}",
            fragments.misplaced
        );
        assert_eq!(
            fragments.figures.keys().collect::<Vec<_>>(),
            ["passes", "unused"]
        );
        assert!(fragments.misplaced_figures.is_empty());
        assert_eq!(
            fragments.figure("passes").as_deref(),
            Some("doc/architecture/fig/passes.svg")
        );
        assert!(!fragments.contains("fig/passes"));
        assert!(
            Fragments::load(&root.join("gone"))
                .unwrap()
                .by_id
                .is_empty()
        );
    }

    #[test]
    fn test_load_figures() {
        // `fig/` holds `<name>.svg` files only, `<name>` snake case.
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../target/source-checks-tests/load-figures");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("fig/sub")).unwrap();
        fs::create_dir_all(root.join("c")).unwrap();
        for file in ["fig/a_1.svg", "fig/Bad.svg", "fig/notes.md", "c/summary.md"] {
            fs::write(root.join(file), "x\n").unwrap();
        }
        let fragments = Fragments::load(&root).unwrap();
        assert_eq!(fragments.figures.keys().collect::<Vec<_>>(), ["a_1"]);
        assert_eq!(
            fragments.misplaced_figures,
            ["fig/Bad.svg", "fig/notes.md", "fig/sub"].map(|f| root.join(f))
        );
        assert_eq!(fragments.by_id.keys().collect::<Vec<_>>(), ["c/summary"]);
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn test_findings() {
        let fragments = fragments(&[
            (
                "pyramid_fusion/summary",
                "Levels, [a][ref:a] and [b][ref:gone].\n",
            ),
            (
                "pyramid_fusion/passes",
                "### Passes\n\nText.\n\n[ref:a]: https://a\n",
            ),
            (
                "pyramid_fusion/heads",
                "Text.\n\n## Up\n\n### Two\n\n```\n# code\n```\n",
            ),
            ("pyramid_fusion/Bad", "### Bad\n"),
            ("gone/levels", "### Levels\n"),
            ("headed/summary", "### Summary\n"),
            (
                "shown/summary",
                "![A][fig:a] in a summary.\n\n`![B][fig:unshown]` in code.\n",
            ),
            ("shown/levels", "### Levels\n\n![A][fig:a]\n\n![C][fig:c]\n"),
        ]);
        let mut fragments = fragments;
        fragments
            .misplaced_figures
            .push(PathBuf::from("a/fig/Bad.svg"));
        for name in ["a", "unshown"] {
            fragments
                .figures
                .insert(name.into(), PathBuf::from(format!("a/fig/{name}.svg")));
        }
        fragments.root = PathBuf::from("a");
        let resolve = |label: &str| match label {
            "ref:a" => Some("https://a".to_string()),
            "fig:a" => Some("a/fig/a.svg".to_string()),
            _ => None,
        };
        let included = BTreeSet::from(
            [
                "pyramid_fusion/summary",
                "pyramid_fusion/passes",
                "pyramid_fusion/heads",
                "pyramid_fusion/Bad",
                "headed/summary",
                "shown/summary",
                "shown/levels",
            ]
            .map(String::from),
        );
        assert_eq!(
            fragments.findings(&registry(), resolve, &included),
            [
                "a/fig/Bad.svg: not a figure: `fig/<name>.svg`, `<name>` lowercase ASCII, digits and `_`",
                "a/gone/levels.md: no concept `gone` in the registry",
                "a/gone/levels.md: nothing includes `gone/levels`",
                "a/headed/summary.md: no concept `headed` in the registry",
                "a/headed/summary.md:1: a heading in `summary`, which has none",
                "a/pyramid_fusion/Bad.md: `pyramid_fusion/Bad` is not `<concept>/<section>`, each lowercase ASCII, digits, `_` and `-`",
                "a/pyramid_fusion/heads.md:1: a section opens with its `###` heading",
                "a/pyramid_fusion/heads.md:3: a heading above `###`, a section's own level",
                "a/pyramid_fusion/heads.md:5: a second `###` heading; a section has one, on its first line",
                "a/pyramid_fusion/passes.md:5: defines `[ref:a]`; the doc comments that include it hold the definitions",
                "a/pyramid_fusion/summary.md:1: `[ref:gone]` names no concept, section or work",
                "a/shown/levels.md: no concept `shown` in the registry",
                "a/shown/levels.md:5: `[fig:c]`, and there is no `a/fig/c.svg`",
                "a/shown/summary.md: no concept `shown` in the registry",
                "a/shown/summary.md:1: `[fig:a]` in `summary`, which every item of the concept includes; a figure goes in a section, which its home item alone includes",
                "`gone`: fragments, but no `summary.md`",
                "a/fig/unshown.svg: no fragment shows `[fig:unshown]`",
            ]
        );
        assert_eq!(
            fragments.labels("pyramid_fusion/summary"),
            ["ref:a", "ref:gone"]
        );
        assert!(fragments.labels("pyramid_fusion/gone").is_empty());
    }

    #[test]
    fn test_extent_findings() {
        let fragments = fragments(&[
            ("pyramid_fusion/summary", "S.\n"),
            ("pyramid_fusion/passes", "### Passes\n"),
            ("pyramid_fusion/merges", "### Merges\n"),
        ]);
        let registry = registry();
        let docs = [
            // The home item: the module, by its own path.
            doc(
                "bunsen::blocks::pyramid",
                &["pyramid_fusion/summary", "pyramid_fusion/passes"],
                &[],
            ),
            // Another item, defined in a private module below its public
            // path: the summary and a section, and no page link.
            doc(
                "bunsen::blocks::pyramid::fusion::PyramidFusion",
                &["pyramid_fusion/summary", "pyramid_fusion/merges"],
                &["ref:x"],
            ),
            // An item the registry doesn't list.
            doc(
                "bunsen::blocks::other::Thing",
                &["pyramid_fusion/summary", "pyramid_fusion/gone"],
                &["mp:pyramid_fusion"],
            ),
        ];
        assert_eq!(
            fragments.extent_findings(&registry, &docs),
            [
                "x.rs: `bunsen::blocks::pyramid::fusion::PyramidFusion` includes `pyramid_fusion/summary`, and links no `[mp:pyramid_fusion]` for the rest",
                "x.rs: `bunsen::blocks::pyramid::fusion::PyramidFusion` includes `pyramid_fusion/merges`: only `pyramid_fusion`'s home item, `bunsen::blocks::pyramid`, includes its sections",
                "x.rs: `bunsen::blocks::other::Thing` includes `pyramid_fusion/summary`, but isn't one of `pyramid_fusion`'s registry items",
                "`pyramid_fusion`: its home item, `bunsen::blocks::pyramid`, doesn't include `pyramid_fusion/merges`",
            ]
        );
        let linked = [
            doc(
                "bunsen::blocks::pyramid",
                &[
                    "pyramid_fusion/summary",
                    "pyramid_fusion/passes",
                    "pyramid_fusion/merges",
                ],
                &[],
            ),
            doc(
                "bunsen::blocks::pyramid::PyramidFusion",
                &["pyramid_fusion/summary"],
                &["mp:pyramid_fusion/passes"],
            ),
        ];
        assert!(fragments.extent_findings(&registry, &linked).is_empty());
    }

    #[test]
    fn test_names_item() {
        assert!(names_item("bunsen::a::X", "bunsen::a::X"));
        assert!(names_item("bunsen::a::X", "bunsen::a::b::c::X"));
        assert!(!names_item("bunsen::a::X", "bunsen::ab::X"));
        assert!(!names_item("bunsen::a::X", "bunsen::a::Y"));
        assert!(!names_item("bunsen::a::b::X", "bunsen::a::X"));
        assert!(!names_item("bunsen::a", "bunsen"));
    }

    #[test]
    fn test_heading_level() {
        assert_eq!(heading_level("### Passes"), Some(3));
        assert_eq!(heading_level("#"), Some(1));
        assert_eq!(heading_level("   ## Two"), Some(2));
        assert_eq!(heading_level("    ## Code"), None);
        assert_eq!(heading_level("#hashtag"), None);
        assert_eq!(heading_level("####### Seven"), None);
    }
}
