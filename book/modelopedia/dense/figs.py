"""SVG figures for the dense-prediction pages (part V), drawn with the book's vocabulary (lng/svgkit.py).

Each public function, <name>(), returns an <svg> string, as the halves' figures do. A fragment shows one as
![..][fig:<name>]; figures.py writes it, standing alone, to crates/public/bunsen/doc/architecture/fig/<name>.svg,
which rustdoc embeds and the book inlines. One or two figures a page.
"""
from lng import svgkit as K  # noqa: F401  (the figures' primitives: box, arrow, text, svg)
