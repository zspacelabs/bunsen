# The Bunsen Modelopedia

An architecture book of bunsen's image, language and speech model families, read as one modular algebra. It is
hand-built HTML and SVG, not mdBook Markdown, and is published beside the Bunsen Book at `modelopedia/`.

- `pages/`: one HTML fragment per page, with placeholders: `{{fig:name}}`, `{{circuit:key|note}}`,
  `{{cite:key}}`, `{{tree}}`, `{{matrix:…}}`, `{{refs}}`, `{{regnet:…}}`, `{{frag:concept/section}}`.
- `references.toml`: the bibliography, one table per work, which `{{cite:key}}` names. Python's `tomllib` reads it.
- `concepts.toml`: the concept registry, one table per page: its key citations and the bunsen items that
  realise it, the only file that maps the book's concepts to code. Each concept's page ends with an "In bunsen"
  box of its items, linked into the API docs.
- `build.py`: the page list, the lineage tree and overview, and the page shell.
- `img/`: conv nets and vision transformers: figures (`figs.py`, `figs_tx.py`), variant circuits
  (`circuits.py`), and the tree and slot matrices (`build.py`).
- `lng/`: language and speech models, laid out the same way, with the circuit boards in `board.py` and
  `board_sp.py`.
- `dense/`: dense prediction (part V): figures (`figs.py`), drawn with `lng/svgkit.py`.
- `figures.py`: the figures the architecture fragments show, written as standalone SVG files into bunsen, and the
  check that they are current.
- `assets/`: the stylesheet and the theme/tree script.
- `preprocess.py`: an mdBook preprocessor that renders the architecture fragments and the registry items' URLs, and
  runs `build.py` on every `mdbook build`.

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

A fragment's figure, `![..][fig:<name>]`, is a committed file, `crates/public/bunsen/doc/architecture/fig/<name>.svg`,
since docs.rs can't run the generators. It is the function `<name>()` of one generator module (`dense/figs.py`, or a
half's `figs*.py`), and `cargo make modelopedia-figures` (`python3 book/modelopedia/figures.py --write`) writes every
figure a fragment shows and removes the rest; CI's book job fails on a file that isn't current. An `<img>` doesn't
see the book's stylesheet, so each file stands alone: its own `<style>` holds the `svg` rules of `assets/style.css`
that its classes use and the colour variables they name, light, then dark under `prefers-color-scheme: dark`, and an
opaque background in the theme's colour. All of it is read from `style.css` when the file is written, so a change
there that a figure uses fails the check until the figures are written again. The dark block follows the reader's
system setting, not rustdoc's theme picker; the background keeps the figure readable when the two differ. The book
inlines the same file without what `figures.py` added (for `{{fig:<name>}}` in a fragment's HTML), so the page's
stylesheet styles it and it follows the book's theme toggle.

`cargo make doc-links` embeds the figure in each doc comment that includes the fragment, after the link definitions:
`#[doc = embed_doc_image::embed_image!("fig:<name>", "doc/architecture/fig/<name>.svg")]`, the file as a base64 data
URI, its path relative to bunsen's manifest, so it builds the same from the published crate. A figure sits in a
section, never in `summary.md`: only the home item includes the sections, so each figure is embedded once.
`source-checks doc-links` fails on a figure with no file, a file no fragment shows (or that isn't `<name>.svg`), a
figure in a summary or in a doc comment's own lines, and a figure two doc comments embed.

Every concept's page ends with an "In bunsen" box: the concept's registry items, most central first, each a link to
its page in the API docs on docs.rs (a module shows its path below `bunsen::`, any other item its name).
`source-checks doc-links --render <dir>` also writes `<dir>/items.json`, each registry item's path to its page's URL.
The page follows rustdoc: an item has its page where it is defined when every module on the way is public and not
`#[doc(hidden)]`; an item defined out of sight, or re-exported `#[doc(inline)]`, has it where it is re-exported. The
kind in the file name (`struct.X.html`, `enum.`, `trait.`, `fn.`, `type.`, `macro.`, `constant.`, a module's
`X/index.html`) is found with `syn`. `source-checks doc-links` fails on a registry item it can't find that way.
The URLs are pinned as the Bunsen Book's own API links are (`book/book.toml`): to bunsen's version when `CI` is set
(`cargo make book-release`, and CI's book build), to `latest` otherwise (`--api-version`).

The output goes to `book/src/modelopedia/` (gitignored), which mdBook copies into the built book unchanged.
`preprocess.py` renders the fragments and the items' URLs into `target/modelopedia/fragments/` (emptied first) and
passes that to `build.py`. doc-links' findings don't stop the book (CI's Clippy job fails on them); the preprocessor
shows them, and an item with no URL shows unlinked. To build the book alone, from the repository root (then open
`book/src/modelopedia/index.html`):

```sh
cargo run -q -p source-checks -- doc-links --render target/modelopedia/fragments
python3 book/modelopedia/build.py --snippets target/modelopedia/fragments
```

`build.py` itself runs no cargo. Only the standard library of Python 3.11 or later (for `tomllib`) is needed, and
cargo for the fragments and the items' URLs.
