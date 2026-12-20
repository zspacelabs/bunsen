"""The figures the architecture fragments show, as standalone SVG files in bunsen.

A fragment (crates/public/bunsen/doc/architecture/<concept>/<section>.md) shows a figure as a Markdown image,
![..][fig:<name>]. Its file is fig/<name>.svg in the same tree: rustdoc embeds it as a data URI (by the
`embed_doc_image::embed_image!` line that `source-checks doc-links --write` puts after the include), and build.py
inlines it where the fragment's HTML has {{fig:<name>}}. docs.rs can't run these generators, so the files are
committed, and CI's book job checks that they are current.

A figure is the function <name>() of one generator module (GENERATORS: dense/figs.py, then the two halves'), drawn
in the book's vocabulary of classes. An <img> doesn't see the page's stylesheet, so each file stands alone
(standalone()): it carries its own <style>, which holds the svg rules of assets/style.css that its classes use, the
colour variables those rules name (light, then dark under prefers-color-scheme: dark), and an opaque background in
the theme's colour. All of it is read from style.css when the file is written, so a change to style.css that a
figure uses makes the file stale, and the check fails until `figures.py --write`. The dark block follows the
reader's system setting, not rustdoc's theme picker; the background keeps the figure readable when the two differ.

The book inlines the same file less what standalone() added (inline()), so the page's stylesheet styles it and the
figure follows the book's theme toggle: the inlined figure is the generator's own SVG.

Run:  python3 figures.py [--write] [--tree TREE]   (default: check, exit 1 on a stale, missing or extra file; TREE
defaults to bunsen's crates/public/bunsen/doc/architecture)
"""
import argparse
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.dont_write_bytecode = True  # keep __pycache__ out of the source tree

from dense import figs as DF
from img import figs as IF
from img import figs_tx as IFT
from lng import figs as LF
from lng import figs_sp as LFS

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[1] / "crates" / "public" / "bunsen" / "doc" / "architecture"
STYLE = HERE / "assets" / "style.css"
FIGURES = "fig"
GENERATORS = [DF, IFT, IF, LFS, LF]

SVG_NS = "http://www.w3.org/2000/svg"
OPEN = re.compile(r'<svg viewBox="0 0 ([0-9.]+) ([0-9.]+)" role="img" aria-label="[^"]*">')
HEAD = re.compile(rf'^<svg xmlns="{re.escape(SVG_NS)}" width="[0-9.]+" height="[0-9.]+" ')
ADDED = re.compile(r'\n<style>\n.*?</style>\n<rect class="fig-bg" [^>]*/>', re.S)
BACKGROUND = ".fig-bg { fill: var(--bg); }"
FIG_LABEL = re.compile(r"\[fig:([a-z][a-z0-9_]*)\]")


# ------------------------------------------------------------------ which figures, drawn by which generator
def shown(tree=TREE):
    """The names of the figures the fragments under `tree` show, sorted; labels in code don't count."""
    names = set()
    for md in sorted(tree.glob("*/*.md")):
        text = re.sub(r"(?ms)^[ \t]*(```|~~~).*?^[ \t]*\1", "", md.read_text(encoding="utf-8"))
        text = re.sub(r"`[^`\n]*`", "", text)
        names.update(FIG_LABEL.findall(text))
    return sorted(names)


def draw(name):
    """The figure `name`, its generator's own SVG: the one public function of that name in GENERATORS."""
    found = [m for m in GENERATORS
             if callable(f := getattr(m, name, None)) and getattr(f, "__module__", None) == m.__name__]
    if len(found) != 1:
        where = ", ".join(m.__name__ for m in found) or "no generator module"
        raise ValueError(f"fig:{name}: drawn by {where}; a figure is one function of {[m.__name__ for m in GENERATORS]}")
    return found[0].__dict__[name]()


# ------------------------------------------------------------------ the standalone file, and back
def vocabulary(css):
    """style.css's light and dark colour variables, and its svg rules as (selector, declarations)."""
    def variables(selector):
        m = re.search(re.escape(selector) + r"\s*\{([^}]*)\}", css)
        if not m:
            raise ValueError(f"{STYLE}: no `{selector} {{..}}` block")
        return dict(re.findall(r"(--[a-z0-9-]+)\s*:\s*([^;]+?)\s*;", m.group(1)))
    rules = [(s.strip(), d.strip()) for s, d in re.findall(r"(?m)^(svg\b[^{]*)\{([^}]*)\}", css)]
    return variables(":root"), variables(':root[data-theme="dark"]'), rules


def style(svg, css):
    """The <style> body of the standalone figure `svg`: the rules its classes use, then their variables' values."""
    light, dark, rules = vocabulary(css)
    used = {c for attr in re.findall(r'class="([^"]*)"', svg) for c in attr.split()}
    kept = [f"{s} {{ {d} }}" for s, d in rules
            if ":hover" not in s and set(re.findall(r"\.([A-Za-z0-9_-]+)", s)) <= used]
    names = list(dict.fromkeys(re.findall(r"var\((--[a-z0-9-]+)\)", BACKGROUND + "".join(kept))))
    missing = [n for n in names if n not in light]
    if missing:
        raise ValueError(f"{STYLE}: no light value for {missing}")
    lines = [":root { " + " ".join(f"{n}: {light[n]};" for n in names) + " }"]
    themed = [n for n in names if n in dark]
    if themed:
        lines.append("@media (prefers-color-scheme: dark) { :root { "
                     + " ".join(f"{n}: {dark[n]};" for n in themed) + " } }")
    return "\n".join(lines + [BACKGROUND] + kept)


def standalone(svg, css):
    """The generator's `svg` as a file that stands alone: the SVG namespace and its size on the root, then its own
    <style> and a background, which inline() takes away again. It must be well-formed XML."""
    m = OPEN.match(svg)
    if not m:
        raise ValueError(f"not a book figure: {svg[:80]!r}")
    w, h = m.groups()
    head = f'<svg xmlns="{SVG_NS}" width="{w}" height="{h}" ' + m.group(0)[len("<svg "):]
    out = (f'{head}\n<style>\n{style(svg, css)}\n</style>\n<rect class="fig-bg" width="{w}" height="{h}" rx="6"/>'
           f"{svg[m.end():]}\n")
    ET.fromstring(out)  # an <img> takes XML: an HTML entity or a stray `&` would break it
    if inline(out) != svg:
        raise AssertionError("inline() doesn't undo standalone()")
    return out


def inline(text):
    """A standalone figure as the book inlines it: the generator's own SVG, which the page's stylesheet styles."""
    return HEAD.sub("<svg ", ADDED.sub("", text.rstrip("\n"), count=1), count=1)


def inline_file(name, tree=TREE):
    """The figure `name`'s file under `tree`, as the book inlines it."""
    path = tree / FIGURES / f"{name}.svg"
    if not path.is_file():
        raise ValueError(f"{{{{fig:{name}}}}}: no {path}; run `python3 book/modelopedia/figures.py --write`")
    return inline(path.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ check or write
def expected(tree=TREE):
    """Each figure the fragments under `tree` show, by name: its standalone file's text."""
    css = STYLE.read_text(encoding="utf-8")
    return {name: standalone(draw(name), css) for name in shown(tree)}


def sync(tree=TREE, write=False):
    """Compares `tree`'s figures with what the generators draw; with `write`, writes the stale and missing ones and
    removes the rest. Returns the problems found (written, with `write`)."""
    want = expected(tree)
    folder = tree / FIGURES
    have = {p.name: p for p in folder.iterdir()} if folder.is_dir() else {}
    problems = []
    for name, text in want.items():
        path = folder / f"{name}.svg"
        if f"{name}.svg" not in have:
            problems.append(f"{path}: missing")
        elif path.read_text(encoding="utf-8") != text:
            problems.append(f"{path}: stale")
        else:
            continue
        if write:
            folder.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    for file, path in sorted(have.items()):
        if file.removesuffix(".svg") not in want or not file.endswith(".svg"):
            problems.append(f"{path}: no fragment shows it")
            if write:
                path.unlink()
    if write and folder.is_dir() and not any(folder.iterdir()):
        folder.rmdir()
    return problems


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check, or write, the standalone figures the fragments show.")
    parser.add_argument("--write", action="store_true", help="write what is stale or missing, and remove the rest")
    parser.add_argument("--tree", type=Path, default=TREE, help=f"the fragment tree (default: {TREE})")
    args = parser.parse_args()
    found = sync(args.tree, args.write)
    for problem in found:
        print(problem)
    n = len(shown(args.tree))
    if args.write:
        print(f"figures: {n} shown, {len(found)} written or removed")
    else:
        print(f"figures: {n} shown, {len(found)} stale, missing or extra"
              + ("; run `python3 book/modelopedia/figures.py --write`" if found else ""))
        sys.exit(1 if found else 0)
