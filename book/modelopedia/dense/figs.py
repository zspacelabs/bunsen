"""SVG figures for the dense-prediction pages (part V), drawn with the book's vocabulary (lng/svgkit.py).

Each public function, <name>(), returns an <svg> string, as the halves' figures do. A fragment shows one as
![..][fig:<name>]; figures.py writes it, standing alone, to crates/public/bunsen/doc/architecture/fig/<name>.svg,
which rustdoc embeds and the book inlines. One or two figures a page.
"""
from lng import svgkit as K


def _pyramid(x, cy, sides, cls, labels):
    """A pyramid of square levels, finest (largest) on top, centred on `x`, each labelled at its right."""
    o, y = "", cy - (sum(sides) + 6 * (len(sides) - 1)) / 2
    for side, label in zip(sides, labels):
        o += K.rect(x - side / 2, y, side, side, cls, 2)
        o += K.text(x + side / 2 + 5, y + side / 2, label, "xs", "start")
        y += side + 6
    return o


def _box(x, y, w, h, label, k, sub):
    """A box: its label, and a note below it in the small text (svgkit's box writes its note extra-small)."""
    return K.rect(x, y, w, h, f"b {k}", 6) + K.text(x + w / 2, y + h / 2 - 8, label) + K.text(x + w / 2, y + h / 2 + 9, sub, "sm")


def dense_macro():
    W, H = 960, 256
    cy = 106
    o = ""
    # The image.
    o += K.rect(14, cy - 44, 88, 88, "cell", 2)
    for i in range(1, 4):
        o += f'<path d="M{14 + 22 * i},{cy - 44} L{14 + 22 * i},{cy + 44} M14,{cy - 44 + 22 * i} L102,{cy - 44 + 22 * i}" class="line"/>'
    o += K.text(58, cy + 58, "image  H × W", "sm")
    o += K.arrow([(106, cy), (124, cy)])
    # The backbone and its maps.
    o += _box(126, cy - 34, 110, 68, "backbone", "conv", "conv net · ViT")
    o += K.text(181, cy - 50, "feature maps", "sm")
    o += K.arrow([(236, cy), (290, cy)])
    o += K.text(263, cy - 10, "taps", "sm")
    # The optional reassemble.
    o += _box(292, cy - 30, 104, 60, "reassemble", "slot", "optional")
    o += K.arrow([(396, cy), (418, cy)])
    # The levels, the fusion, the fused levels.
    o += _pyramid(448, cy, [40, 28, 18], "b conv", ["s", "2s", "4s"])
    o += K.text(448, cy - 66, "levels", "sm")
    o += K.arrow([(486, cy), (506, cy)])
    o += _box(508, cy - 34, 118, 68, "pyramid fusion", "mix", "passes ↓ ↑")
    o += K.arrow([(626, cy), (646, cy)])
    o += _pyramid(676, cy, [40, 28, 18], "b mix", ["s", "2s", "4s"])
    o += K.text(676, cy - 66, "fused levels", "sm")
    # The heads, and their named sets of maps.
    heads = [("towers", "one map per level"), ("map head", "one map"), ("fused head", "fusion, then heads")]
    for j, (label, sub) in enumerate(heads):
        y = cy - 76 + j * 54
        o += K.arrow([(714, cy), (734, y + 22)])
        o += _box(736, y, 112, 44, label, "pool", sub)
    o += K.text(792, cy - 92, "heads", "sm")
    sets = [("boxes", "s, 2s, 4s"), ("classes", "s, 2s, 4s"), ("prototypes", "s / 2"), ("depth", "1")]
    for j, (name, strides) in enumerate(sets):
        y = cy - 76 + j * 40
        o += K.rect(866, y, 86, 30, "b io", 4)
        o += K.text(909, y + 10, name, "sm") + K.text(909, y + 22, f"stride {strides}", "xs")
    o += K.arrow([(848, cy - 58), (862, cy - 61)]) + K.arrow([(848, cy - 50), (862, cy - 21)])
    o += K.arrow([(848, cy), (862, cy + 19)]) + K.arrow([(848, cy + 54), (862, cy + 59)])
    o += K.text(909, cy - 92, "named sets of maps", "sm")
    o += K.text(480, 218, "every map keeps its stride: the input's size over its own, exactly (a fraction for a map finer than a "
                "whole stride)", "sm")
    o += K.text(480, 238, "the model stops at raw maps; a decoder outside it reads each set by name: boxes, masks, class maps, "
                "depth", "sm")
    return K.svg(W, H, o, "The dense model")
