//! The check itself: its arguments, and the run over the book and the
//! registry module.

use std::{
    fs,
    path::PathBuf,
};

use super::{
    bibliography::Bibliography,
    registry::{
        Pages,
        Registry,
    },
    registry_module,
};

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
