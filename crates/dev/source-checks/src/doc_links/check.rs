//! The check itself: its arguments, and the run over the book, the crates'
//! doc comments and the registry module.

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
    bibliography::Bibliography,
    doc_comments::{
        self,
        FIGURE_PREFIX,
        INCLUDE_MACRO,
    },
    fragments::Fragments,
    item_pages::{
        ItemPages,
        docs_rs_url,
    },
    items,
    registry::{
        Pages,
        Registry,
    },
    registry_module,
};

/// Where the book is published: a concept's page is `<BOOK_URL><page>.html`.
pub const BOOK_URL: &str = "https://zspacelabs.ai/bunsen/book/modelopedia/";

/// The file `--render` writes the registry items' URLs to, in its
/// directory: a JSON object, each item's path to its page's URL.
pub const ITEMS_JSON: &str = "items.json";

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

    /// The tree of architecture fragments: `<concept>/<section>.md`.
    #[arg(long, default_value = "crates/public/bunsen/doc/architecture")]
    pub fragments: PathBuf,

    /// The registry module.
    #[arg(
        long,
        default_value = "crates/public/bunsen/src/modelopedia_registry.rs"
    )]
    pub registry_module: PathBuf,

    /// Also write each fragment's HTML for the book to
    /// `<DIR>/<concept>/<section>.html`, which a page takes in by
    /// `{{frag:<concept>/<section>}}`, and `<DIR>/items.json`: each registry
    /// item's page in the API docs, by its path.
    #[arg(long, value_name = "DIR")]
    pub render: Option<PathBuf>,

    /// The bunsen version whose docs on docs.rs `items.json` links: a
    /// release (`0.47.0`), or `latest`.
    #[arg(long, value_name = "VERSION", default_value = "latest")]
    pub api_version: String,
}

/// Runs the check; `Ok(false)` when it finds anything.
///
/// # Errors
/// When a file can't be read or parsed, or (with `--write`) written.
pub fn run(args: &DocLinksArgs) -> Result<bool, String> {
    let findings = findings(args)?;
    for finding in &findings {
        println!("{finding}");
    }
    println!("doc-links: {} findings", findings.len());
    Ok(findings.is_empty())
}

/// The check's findings; with `--write`, what is out of date is rewritten
/// (and said so) rather than found. With `--render`, the fragments' HTML and
/// the registry items' URLs are written too, findings or not.
///
/// # Errors
/// When a file can't be read or parsed, or (with `--write` or `--render`)
/// written.
pub fn findings(args: &DocLinksArgs) -> Result<Vec<String>, String> {
    let bibliography = Bibliography::load(&args.book.join("references.toml"))?;
    let registry = Registry::load(&args.book.join("concepts.toml"))?;
    let pages = Pages::load(&args.book.join("pages"))?;
    let fragments = Fragments::load(&args.fragments)?;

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

    let resolve = |label: &str| resolve(label, &bibliography, &registry, &pages, &fragments);
    if let Some(dir) = &args.render {
        let rendered = fragments.render(dir, resolve)?;
        println!("rendered {rendered} fragments into {}", dir.display());
    }

    // A page's `{{frag:..}}` includes the fragment, as a doc comment does.
    let mut included = BTreeSet::new();
    for (id, slugs) in &pages.fragments {
        if fragments.contains(id) {
            included.insert(id.clone());
            continue;
        }
        for slug in slugs {
            findings.push(format!(
                "{}: `{{{{frag:{id}}}}}`, and there is no `{}`",
                args.book
                    .join("pages")
                    .join(format!("{slug}.html"))
                    .display(),
                args.fragments.join(format!("{id}.md")).display()
            ));
        }
    }
    let mut docs = Vec::new();
    let mut embeds: BTreeMap<String, Vec<String>> = BTreeMap::new();
    // The crates the registry's items are in, scanned for their pages.
    let crates: BTreeSet<&str> = registry
        .concepts
        .values()
        .flat_map(|c| &c.items)
        .filter_map(|item| item.split("::").next())
        .collect();
    let mut item_pages = ItemPages::default();
    let mut files = Vec::new();
    collect_rs(&args.sources, &mut files)?;
    files.sort();
    for file in files {
        let text = fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
        if let Some(module) = items::module_path(&file)
            && crates.contains(module[0].as_str())
        {
            item_pages
                .add_file(&module, &text)
                .map_err(|e| format!("{}: {e}", file.display()))?;
        }
        let rewrite = doc_comments::rewrite(&text, resolve, |id| fragments.labels(id));
        for used in &rewrite.uses {
            if let Some(key) = used.label.strip_prefix("ref:") {
                cited.insert(key.to_string());
            }
            if used.label.starts_with(FIGURE_PREFIX) {
                findings.push(format!(
                    "{}:{}: `[{}]`: a figure is shown by a fragment, not a doc comment's own lines",
                    file.display(),
                    used.line,
                    used.label
                ));
            } else if resolve(&used.label).is_none() {
                findings.push(format!(
                    "{}:{}: `[{}]` names no concept, section or work",
                    file.display(),
                    used.line,
                    used.label
                ));
            }
        }
        for include in &rewrite.includes {
            if !fragments.contains(&include.id) {
                findings.push(format!(
                    "{}:{}: includes `{}`, and there is no `{}`",
                    file.display(),
                    include.line,
                    include.id,
                    args.fragments.join(format!("{}.md", include.id)).display()
                ));
            }
            included.insert(include.id.clone());
        }
        if text.contains(INCLUDE_MACRO) {
            docs.extend(items::item_docs(&file, &text)?);
        }
        for embed in &rewrite.embeds {
            embeds.entry(embed.name.clone()).or_default().push(format!(
                "{}:{}",
                file.display(),
                embed.line
            ));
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
    let mut urls = BTreeMap::new();
    for id in &registry.order {
        for item in &registry.concepts[id].items {
            match item_pages.page(item) {
                Ok(page) => {
                    urls.insert(item.clone(), docs_rs_url(&args.api_version, &page));
                }
                Err(why) => findings.push(format!(
                    "concepts.toml: `{id}`: `{item}`: {why}, so it has no page in the API docs"
                )),
            }
        }
    }
    if let Some(dir) = &args.render {
        let path = dir.join(ITEMS_JSON);
        let mut json = serde_json::to_string_pretty(&urls).map_err(|e| e.to_string())?;
        json.push('\n');
        fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        fs::write(&path, json).map_err(|e| format!("{}: {e}", path.display()))?;
        println!("wrote {} item URLs into {}", urls.len(), path.display());
    }
    for fragment in fragments.by_id.values() {
        for used in fragment.uses() {
            if let Some(key) = used.label.strip_prefix("ref:") {
                cited.insert(key.to_string());
            }
        }
    }
    findings.extend(fragments.findings(&registry, resolve, &included));
    findings.extend(fragments.extent_findings(&registry, &docs));
    for (name, places) in &embeds {
        if places.len() > 1 {
            findings.push(format!(
                "`[{FIGURE_PREFIX}{name}]` is embedded by {} doc comments ({}); a figure is embedded once, by its concept's home item",
                places.len(),
                places.join(", ")
            ));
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
    Ok(findings)
}

/// The URL a label names, if it names anything: `mp:<concept>` a concept's
/// page, `mp:<concept>/<section>` a section of it (an anchor on the page, or
/// a fragment, whose file name is its anchor), `ref:<key>` a work; and for
/// `fig:<name>`, the figure's file, by its path in its crate.
pub fn resolve(
    label: &str,
    bibliography: &Bibliography,
    registry: &Registry,
    pages: &Pages,
    fragments: &Fragments,
) -> Option<String> {
    if let Some(key) = label.strip_prefix("ref:") {
        return bibliography.url(key).map(str::to_string);
    }
    if let Some(name) = label.strip_prefix(FIGURE_PREFIX) {
        return fragments.figure(name);
    }
    let name = label.strip_prefix("mp:")?;
    let (id, section) = match name.split_once('/') {
        Some((id, section)) => (id, Some(section)),
        None => (name, None),
    };
    let page = &registry.concepts.get(id)?.page;
    match section {
        None => Some(format!("{BOOK_URL}{page}.html")),
        Some(section) => (pages
            .anchors
            .get(page)
            .is_some_and(|anchors| anchors.contains(section))
            || fragments.has_section(id, section))
        .then(|| format!("{BOOK_URL}{page}.html#{section}")),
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
        let mut fragments = Fragments::default();
        fragments.add("residual_unit/summary", "s.md".into(), "S.\n");
        fragments.add("residual_unit/preact", "p.md".into(), "### Pre\n");
        fragments
            .figures
            .insert("post_vs_pre".into(), "fig/post_vs_pre.svg".into());
        let url = |label| resolve(label, &bibliography, &registry, &pages, &fragments);
        assert_eq!(
            url("fig:post_vs_pre").as_deref(),
            Some("doc/architecture/fig/post_vs_pre.svg")
        );
        assert_eq!(url("fig:gone"), None);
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
        assert_eq!(
            url("mp:residual_unit/preact").as_deref(),
            Some("https://zspacelabs.ai/bunsen/book/modelopedia/c-residual.html#preact")
        );
        assert_eq!(url("mp:residual_unit/summary"), None);
        assert_eq!(url("mp:residual_unit/gone"), None);
        assert_eq!(url("mp:gone"), None);
        assert_eq!(url("ref:gone"), None);
    }

    #[test]
    fn test_findings_on_the_fixture() {
        // `testdata/doc_links`: a book, a crate and its fragment tree, with
        // the link definitions written and one of each fragment finding.
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/doc_links");
        let args = DocLinksArgs {
            write: false,
            book: root.join("book"),
            sources: root.join("crates"),
            fragments: root.join("crates/bunsen/doc/architecture"),
            registry_module: root.join("crates/bunsen/src/modelopedia_registry.rs"),
            render: None,
            api_version: "latest".to_string(),
        };
        let prefix = format!("{}/", root.display());
        let found: Vec<String> = findings(&args)
            .unwrap()
            .iter()
            .map(|f| f.replace(&prefix, ""))
            .collect();
        let pyramid = "crates/bunsen/src/blocks/pyramid/mod.rs";
        let tower = "crates/bunsen/src/blocks/heads/tower.rs";
        let tree = "crates/bunsen/doc/architecture";
        // `dense_algebra` has no items: only its page includes its fragments.
        // `pyramid_fusion/passes` shows `fig:passes`, which its home item
        // embeds; so does `dense_heads/summary`, out of place.
        assert_eq!(
            found,
            [
                format!(
                    "book/pages/d-algebra.html: `{{{{frag:dense_algebra/gone}}}}`, and there is no `{tree}/dense_algebra/gone.md`"
                ),
                format!(
                    "{tower}:4: `[fig:passes]`: a figure is shown by a fragment, not a doc comment's own lines"
                ),
                format!(
                    "{pyramid}:43: includes `pyramid_fusion/gone`, and there is no `{tree}/pyramid_fusion/gone.md`"
                ),
                "concepts.toml: `dense_heads`: `bunsen::blocks::heads::Gone`: no public item `Gone` in `bunsen::blocks::heads`, so it has no page in the API docs".to_string(),
                format!("{tree}/stray.md: not a fragment: `<concept>/<section>.md`"),
                format!(
                    "{tree}/dense_algebra/taps.md:7: `[fig:dense_taps]`, and there is no `{tree}/fig/dense_taps.svg`"
                ),
                format!(
                    "{tree}/dense_heads/summary.md:2: `[fig:passes]` in `summary`, which every item of the concept includes; a figure goes in a section, which its home item alone includes"
                ),
                format!("{tree}/pyramid_fusion/unused.md: nothing includes `pyramid_fusion/unused`"),
                format!("{tree}/unregistered/summary.md: no concept `unregistered` in the registry"),
                format!("{tree}/unregistered/summary.md: nothing includes `unregistered/summary`"),
                format!("{tree}/fig/unused.svg: no fragment shows `[fig:unused]`"),
                format!(
                    "{pyramid}: `bunsen::blocks::pyramid::PyramidReassemble` includes `pyramid_fusion/summary`, and links no `[mp:pyramid_fusion]` for the rest"
                ),
                format!(
                    "{pyramid}: `bunsen::blocks::pyramid::PyramidReassemble` includes `pyramid_fusion/merges`: only `pyramid_fusion`'s home item, `bunsen::blocks::pyramid`, includes its sections"
                ),
                format!(
                    "{pyramid}: `bunsen::blocks::pyramid::Unlisted` includes `pyramid_fusion/summary`, but isn't one of `pyramid_fusion`'s registry items"
                ),
                "`pyramid_fusion`: its home item, `bunsen::blocks::pyramid`, doesn't include `pyramid_fusion/merges`".to_string(),
                "`pyramid_fusion`: its home item, `bunsen::blocks::pyramid`, doesn't include `pyramid_fusion/unused`".to_string(),
                format!(
                    "`[fig:passes]` is embedded by 2 doc comments ({tower}:3, {pyramid}:1); a figure is embedded once, by its concept's home item"
                ),
            ]
        );
    }

    #[test]
    fn test_render_on_the_fixture() {
        // Every fragment of the fixture's tree is rendered, findings or not.
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/doc_links");
        let out = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../target/source-checks-tests/render-fixture");
        let _ = fs::remove_dir_all(&out);
        let args = DocLinksArgs {
            write: false,
            book: root.join("book"),
            sources: root.join("crates"),
            fragments: root.join("crates/bunsen/doc/architecture"),
            registry_module: root.join("crates/bunsen/src/modelopedia_registry.rs"),
            render: Some(out.clone()),
            api_version: "0.47.0".to_string(),
        };
        assert!(!findings(&args).unwrap().is_empty());
        let mut rendered = Vec::new();
        collect_files(&out, &mut rendered);
        rendered.sort();
        assert_eq!(
            rendered,
            [
                "dense_algebra/summary.html",
                "dense_algebra/taps.html",
                "dense_heads/summary.html",
                "items.json",
                "pyramid_fusion/merges.html",
                "pyramid_fusion/passes.html",
                "pyramid_fusion/summary.html",
                "pyramid_fusion/unused.html",
                "unregistered/summary.html",
            ]
            .map(|f| out.join(f))
        );
        // Each registry item's page, on docs.rs at the version asked for;
        // `TowerHead`'s module is private, so it is documented where
        // `heads` re-exports it. `Gone` is not there.
        assert_eq!(
            fs::read_to_string(out.join(ITEMS_JSON)).unwrap(),
            r#"{
  "bunsen::blocks::heads::TowerHead": "https://docs.rs/bunsen/0.47.0/bunsen/blocks/heads/struct.TowerHead.html",
  "bunsen::blocks::pyramid": "https://docs.rs/bunsen/0.47.0/bunsen/blocks/pyramid/index.html",
  "bunsen::blocks::pyramid::PyramidFusion": "https://docs.rs/bunsen/0.47.0/bunsen/blocks/pyramid/struct.PyramidFusion.html",
  "bunsen::blocks::pyramid::PyramidReassemble": "https://docs.rs/bunsen/0.47.0/bunsen/blocks/pyramid/struct.PyramidReassemble.html"
}
"#
        );
        assert_eq!(
            fs::read_to_string(out.join("dense_algebra/taps.html")).unwrap(),
            r#"<section>
<h2 id="taps">Backbone taps</h2>
<p>A dense model reads its backbone at several <b>levels</b>, <i>each</i> a map with a
level’s stride; see <a href="d-pyramid.html#passes">the passes</a> and
<a href="d-algebra.html">the algebra</a>, after He et al. 2016{{cite:he2016}} {{cite:lin2017fpn}}.</p>
<figure class="fig">{{fig:dense_taps}}
<figcaption><b>Taps.</b> Each stage’s output is a level, as in Lin et al. 2017{{cite:lin2017fpn}}.</figcaption></figure>
<h3>Strides</h3>
<div class="tbl-wrap"><table><thead><tr><th>level</th><th>stride</th></tr></thead><tbody>
<tr><td><code>P3</code></td><td>8</td></tr>
</tbody></table>
</div>
</section>
"#
        );
        fs::remove_dir_all(&out).unwrap();
    }

    fn collect_files(
        dir: &Path,
        out: &mut Vec<PathBuf>,
    ) {
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                collect_files(&path, out);
            } else {
                out.push(path);
            }
        }
    }
}
