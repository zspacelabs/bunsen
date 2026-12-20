# The Bunsen Modelopedia

An architecture book of bunsen's image, language and speech model families, read as one modular algebra. It is
hand-built HTML and SVG, not mdBook Markdown, and is published beside the Bunsen Book at `modelopedia/`.

- `pages/`: one HTML fragment per page, with placeholders: `{{fig:name}}`, `{{circuit:key|note}}`,
  `{{cite:key}}`, `{{tree}}`, `{{matrix:…}}`, `{{refs}}`, `{{regnet:…}}`, `{{frag:concept/section}}`.
- `references.toml`: the bibliography, one table per work, which `{{cite:key}}` names. Python's `tomllib` reads it.
- `concepts.toml`: the concept registry, one table per page: its key citations and the bunsen items that
  realise it, the only file that maps the book's concepts to code.
- `build.py`: the page list, the lineage tree and overview, and the page shell.
- `img/`: conv nets and vision transformers: figures (`figs.py`, `figs_tx.py`), variant circuits
  (`circuits.py`), and the tree and slot matrices (`build.py`).
- `lng/`: language and speech models, laid out the same way, with the circuit boards in `board.py` and
  `board_sp.py`.
- `assets/`: the stylesheet and the theme/tree script.
- `preprocess.py`: an mdBook preprocessor that renders the architecture fragments and runs `build.py` on every
  `mdbook build`.

The crates' docs cite the book by link labels: `[The Residual Unit][mp:residual_unit]` (a concept's page),
`[..][mp:residual_unit/geometry]` (a section of it), `[He et al. 2016][ref:he2016]` (a work). `cargo make doc-links`
writes what follows from the two files: each doc comment's link definitions, at its end, and the `#[cfg(doc)]`
module `bunsen::modelopedia_registry`, whose intra-doc links fail `cargo doc` on a renamed item. CI's
`source-checks doc-links` fails on anything out of date, and on a label, citation or page the files lack.

A concept's text is Markdown in the published crate, which docs.rs builds from: architecture fragments,
`crates/public/bunsen/doc/architecture/<concept>/<section>.md`, a directory per registry concept and a file per
section of its page (the file name is the section's anchor). `summary.md` opens the concept, with no heading; every
other section opens with its own `###` heading, its level under an item's `## Architecture`, and holds none above it.
bunsen's docs include a fragment with the crate-private macro, `#[doc = architecture_doc!("pyramid_fusion/summary")]`
on an item or `#![doc = architecture_doc!(..)]` in a module's own docs, among the doc comment's `///` or `//!` lines.
A fragment uses labels as a doc comment does and defines none: `cargo make doc-links` defines them at the end of each
doc comment that includes it. The registry decides who includes what: a concept's first item, its home, includes the
summary and every section; each of its other items includes the summary alone, and links the page
(`See [..][mp:pyramid_fusion]`) for the rest. `[mp:<concept>/<section>]` names a fragment's section as well as an
anchor on a page. `source-checks doc-links` fails on a fragment out of place, of an unregistered concept, or that
nothing includes; on an include of a missing fragment; and on an include that breaks the home rule. Clippy lints
a fragment as the docs that include it (`doc_markdown`): a model name such as `YOLOv8` is either in backticks or in
`crates/public/bunsen/clippy.toml`'s `doc-valid-idents`.

A page takes in a fragment with `{{frag:<concept>/<section>}}`, which counts as an include: a concept whose fragments
only the book shows is complete, and a `{{frag:..}}` of a missing fragment is a finding. `source-checks doc-links
--render <dir>` writes each fragment's HTML to `<dir>/<concept>/<section>.html` with `pulldown-cmark`, the parser
rustdoc uses, under rustdoc's options. It keeps the pages' HTML: the summary is a `<div class="prose">`, any other
section a `<section>` whose `###` heading is the page's `<h2 id="<section>">` (headings below it move up a level);
`[..][ref:key]` is its text followed by `{{cite:key}}` (`[ref:key]` alone is the citation alone), so the page numbers
its citations as before; `[..][mp:concept/section]` is a relative link, `c-x.html#section`; `![..][fig:name]` is
`{{fig:name}}`. An image alone in its paragraph is a `<figure class="fig">`, and a next paragraph that opens in bold is
its `<figcaption>` (rustdoc shows the image, then the paragraph):

```markdown
![Post- versus pre-activation][fig:post_vs_pre]

**Where the nonlinearity sits.** In v1 the sum passes through a ReLU …
```

Bold and italics are `<b>` and `<i>`, a table sits in a `<div class="tbl-wrap">`, and a `{` in the text is `&#123;`,
so no fragment text reads as a placeholder.

The output goes to `book/src/modelopedia/` (gitignored), which mdBook copies into the built book unchanged.
`preprocess.py` renders the fragments into `target/modelopedia/fragments/` (emptied first) and passes that to
`build.py`. doc-links' findings don't stop the book (CI's Clippy job fails on them); the preprocessor shows them.
`python3 build.py` builds the book alone; open `../src/modelopedia/index.html`. A page that takes in a fragment
needs its HTML: from the repository root,

```sh
cargo run -q -p source-checks -- doc-links --render target/modelopedia/fragments
python3 book/modelopedia/build.py --snippets target/modelopedia/fragments
```

`build.py` itself runs no cargo. Only the standard library of Python 3.11 or later (for `tomllib`) is needed, and
cargo for the fragments.
