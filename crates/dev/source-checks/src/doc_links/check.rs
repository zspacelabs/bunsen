//! The check itself: its arguments, and the run over the book, the crates'
//! doc comments and the registry module.

use std::{
    fs,
    path::{
        Path,
        PathBuf,
    },
};

use super::{
    bibliography::Bibliography,
    doc_comments,
    registry::{
        Pages,
        Registry,
    },
    registry_module,
};

/// Where the book is published: a concept's page is `<BOOK_URL><page>.html`.
pub const BOOK_URL: &str = "https://zspacelabs.ai/bunsen/book/modelopedia/";

/// The `doc-links` check's arguments.
#[derive(Debug, clap::Args)]
pub struct DocLinksArgs {
    /// Rewrite what is out of date with the registry, rather than failing on
    /// it.
    #[arg(long)]
    pub write: bool,

    /// The book's source: `references.toml`, `concepts.toml` and `pages/`.
    #[arg(long, default_value = "book/modelopedia")]
    pub book: PathBuf,

    /// The tree of Rust sources whose doc comments may use labels.
    #[arg(long, default_value = "crates/public")]
    pub sources: PathBuf,

    /// The registry module.
    #[arg(
        long,
        default_value = "crates/public/bunsen/src/modelopedia_registry.rs"
    )]
    pub registry_module: PathBuf,
}

/// Runs the check; `Ok(false)` when it finds anything.
///
/// # Errors
/// When a file can't be read or parsed, or (with `--write`) written.
pub fn run(args: &DocLinksArgs) -> Result<bool, String> {
    let bibliography = Bibliography::load(&args.book.join("references.toml"))?;
    let registry = Registry::load(&args.book.join("concepts.toml"))?;
    let pages = Pages::load(&args.book.join("pages"))?;

    let mut findings = Vec::new();
    for key in &pages.cited {
        if bibliography.url(key).is_none() {
            findings.push(format!("pages: `{key}` is cited, not in the bibliography"));
        }
    }
    for finding in registry.findings(&pages, &bibliography) {
        findings.push(format!("concepts.toml: {finding}"));
    }
    let mut cited = pages.cited.clone();
    cited.extend(registry.cited());

    let resolve = |label: &str| resolve(label, &bibliography, &registry, &pages);
    let mut files = Vec::new();
    collect_rs(&args.sources, &mut files)?;
    files.sort();
    for file in files {
        let text = fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
        let rewrite = doc_comments::rewrite(&text, resolve);
        for used in &rewrite.uses {
            if let Some(key) = used.label.strip_prefix("ref:") {
                cited.insert(key.to_string());
            }
            if resolve(&used.label).is_none() {
                findings.push(format!(
                    "{}:{}: `[{}]` names no concept, section or work",
                    file.display(),
                    used.line,
                    used.label
                ));
            }
        }
        if rewrite.text != text {
            if args.write {
                fs::write(&file, rewrite.text).map_err(|e| format!("{}: {e}", file.display()))?;
                println!("wrote {}", file.display());
            } else {
                findings.push(format!(
                    "{}: link definitions out of date; run `cargo make doc-links`",
                    file.display()
                ));
            }
        }
    }
    for finding in bibliography.findings(&cited) {
        findings.push(format!("references.toml: {finding}"));
    }

    let module = &args.registry_module;
    let rendered = registry_module::render(&registry);
    if fs::read_to_string(module).ok().as_deref() != Some(rendered.as_str()) {
        if args.write {
            fs::write(module, rendered).map_err(|e| format!("{}: {e}", module.display()))?;
            println!("wrote {}", module.display());
        } else {
            findings.push(format!(
                "{}: out of date with the registry; run `cargo make doc-links`",
                module.display()
            ));
        }
    }

    for finding in &findings {
        println!("{finding}");
    }
    println!("doc-links: {} findings", findings.len());
    Ok(findings.is_empty())
}

/// The URL a label names, if it names anything: `mp:<concept>` a concept's
/// page, `mp:<concept>/<section>` an anchor on it, `ref:<key>` a work.
pub fn resolve(
    label: &str,
    bibliography: &Bibliography,
    registry: &Registry,
    pages: &Pages,
) -> Option<String> {
    if let Some(key) = label.strip_prefix("ref:") {
        return bibliography.url(key).map(str::to_string);
    }
    let name = label.strip_prefix("mp:")?;
    let (id, section) = match name.split_once('/') {
        Some((id, section)) => (id, Some(section)),
        None => (name, None),
    };
    let page = &registry.concepts.get(id)?.page;
    match section {
        None => Some(format!("{BOOK_URL}{page}.html")),
        Some(section) => pages
            .anchors
            .get(page)
            .filter(|anchors| anchors.contains(section))
            .map(|_| format!("{BOOK_URL}{page}.html#{section}")),
    }
}

/// Every `.rs` file under `dir`, but in a `target` directory.
fn collect_rs(
    dir: &Path,
    out: &mut Vec<PathBuf>,
) -> Result<(), String> {
    let entries = fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for entry in entries {
        let path = entry.map_err(|e| format!("{}: {e}", dir.display()))?.path();
        if path.is_dir() {
            if path.file_name().is_some_and(|n| n != "target") {
                collect_rs(&path, out)?;
            }
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve() {
        let bibliography = Bibliography::parse(
            "[he2016]\nauthors = \"K\"\nyear = 2016\ntitle = \"T\"\nvenue = \"V\"\nurl = \"https://arxiv.org/abs/1512.03385\"\n",
        )
        .unwrap();
        let registry =
            Registry::parse("[residual_unit]\npage = \"c-residual\"\ncites = []\nitems = []\n")
                .unwrap();
        let mut pages = Pages::default();
        pages.add("c-residual", "<h2 id=\"geometry\">");
        let url = |label| resolve(label, &bibliography, &registry, &pages);
        assert_eq!(
            url("ref:he2016").as_deref(),
            Some("https://arxiv.org/abs/1512.03385")
        );
        assert_eq!(
            url("mp:residual_unit").as_deref(),
            Some("https://zspacelabs.ai/bunsen/book/modelopedia/c-residual.html")
        );
        assert_eq!(
            url("mp:residual_unit/geometry").as_deref(),
            Some("https://zspacelabs.ai/bunsen/book/modelopedia/c-residual.html#geometry")
        );
        assert_eq!(url("mp:residual_unit/gone"), None);
        assert_eq!(url("mp:gone"), None);
        assert_eq!(url("ref:gone"), None);
    }
}
