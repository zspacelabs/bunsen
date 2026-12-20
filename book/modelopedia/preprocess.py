"""mdBook preprocessor: builds The Bunsen Modelopedia into the book's src/modelopedia/ before the renderers run.

mdBook copies every non-Markdown file under src/ into the built book unchanged, so the generated HTML is published
beside the book at <site>/modelopedia/, and a chapter links to it. The book's chapters pass through untouched.

Wired up in book.toml:

    [preprocessor.modelopedia]
    command = "python3 modelopedia/preprocess.py"

First it renders the architecture fragments (crates/public/bunsen/doc/architecture/) to HTML with
`cargo run -p source-checks -- doc-links --render`, into target/modelopedia/fragments/ (under CARGO_TARGET_DIR, if
set), emptied first, with items.json, the registry items' pages in the API docs; then build.py takes in the fragments
for each {{frag:..}} and the URLs for each "In bunsen" box. doc-links' findings don't stop the book (CI's Clippy job
fails on them); they are shown on stderr. It needs Python 3's standard library and cargo.

The URLs point at docs.rs, pinned as the book's own API links are (book.toml): to bunsen's version when `CI` is set
(a release build, `cargo make book-release`, and CI's), to `latest` otherwise.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

REPO = Path(__file__).resolve().parents[2]


def api_version():
    """The bunsen version the API links pin: bunsen's own, from cargo's metadata, when `CI` is set; else `latest`."""
    if not os.environ.get("CI"):
        return "latest"
    meta = subprocess.run(["cargo", "metadata", "--no-deps", "--format-version", "1"],
                          cwd=REPO, stdout=subprocess.PIPE, text=True, check=True)
    return next(p["version"] for p in json.loads(meta.stdout)["packages"] if p["name"] == "bunsen")


def render_fragments():
    """Renders the fragments' HTML and the items' URLs into an emptied directory, and returns it."""
    snippets = REPO / os.environ.get("CARGO_TARGET_DIR", "target") / "modelopedia" / "fragments"
    shutil.rmtree(snippets, ignore_errors=True)
    run = subprocess.run(
        ["cargo", "run", "-q", "-p", "source-checks", "--", "doc-links", "--render", str(snippets),
         "--api-version", api_version()],
        cwd=REPO, stdout=subprocess.PIPE, text=True)
    # mdBook reads the book from stdout: doc-links' report goes to stderr. Exit 1 is findings, rendered all the same.
    if run.returncode != 0:
        sys.stderr.write(run.stdout)
    if run.returncode not in (0, 1):
        raise SystemExit(f"modelopedia: rendering the fragments failed (exit {run.returncode})")
    return snippets


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "supports":
        return 0  # every renderer: it only writes static files
    context, book = json.load(sys.stdin)
    root = Path(context["root"])
    src = context["config"]["book"].get("src", "src")
    import build
    build.build(root / src / "modelopedia", render_fragments())
    json.dump(book, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
