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


def _dot(x, y):
    """A kept map: a dot on its lane."""
    return f'<circle cx="{x}" cy="{y}" r="3.5" class="dot"/>'


def _wire(pts):
    """A line without a head: a lane, or a tap up to the bus."""
    return K.arrow(pts, head=False)


def map_aggregate():
    W, H, ROW = 960, 412, 128
    CAT, FUSE = 712, 786
    o = ""
    rows = [
        ("halves", "keep all · bypass first", "C2f · C3k2"),
        ("projections", "keep last · chain first", "C3k"),
        ("whole", "keep all · no bypass", "SPPF"),
    ]
    for i, (name, rule, who) in enumerate(rows):
        r = 14 + i * ROW
        mid = r + 50
        o += K.text(14, mid - 18, name, "ttl", "start")
        o += K.text(14, mid, rule, "sm", "start")
        o += K.text(14, mid + 16, who, "xs", "start")
        o += K.text(184, mid, "x", "mt")
        # The concatenation and the fuse, the same in every row.
        o += K.rect(CAT, r, 50, 100, "b io", 6) + K.text(CAT + 25, mid - 8, "cat") + K.text(CAT + 25, mid + 9, "channels", "xs")
        o += K.arrow([(CAT + 50, mid), (FUSE - 2, mid)])
        o += _box(FUSE, mid - 22, 100, 44, "fuse", "conv", "conv block")
        o += K.arrow([(FUSE + 100, mid), (FUSE + 122, mid)])
        o += K.text(FUSE + 134, mid, "y", "mt")
        if i == 0:
            # Halves: one entry conv, its channel halves the bypass (top) and the chain's input.
            bypass, bus, chain = r + 10, r + 46, r + 86
            o += K.arrow([(194, mid), (210, mid)])
            o += _box(212, mid - 22, 92, 44, "entry", "conv", "1×1 conv")
            o += K.arrow([(304, mid - 10), (318, mid - 10), (318, bypass), (CAT - 2, bypass)])
            o += K.text(512, bypass - 8, "bypass: one half, h channels", "xs")
            o += _wire([(304, mid + 10), (318, mid + 10), (318, chain), (336, chain)])
            taps = [336]
            for j, x in enumerate((360, 500)):
                o += K.arrow([(taps[-1], chain), (x - 2, chain)])
                o += _box(x, chain - 16, 110, 32, f"unit {j + 1}", "mix", "residual pair")
                taps.append(x + 126)
                o += _wire([(x + 110, chain), (x + 126, chain)])
            o += K.text(336, chain + 22, "c: the other half", "xs")
            for x in taps:
                o += _wire([(x, chain), (x, bus)]) + _dot(x, chain)
            o += K.arrow([(taps[0], bus), (CAT - 2, bus)])
            o += K.text(690, bus - 8, "(2 + n)·h", "xs", "end")
        elif i == 1:
            # Projections: two entry convs; the chain's (top) is kept last and goes first.
            chain, bypass = r + 24, r + 80
            o += _wire([(194, mid), (200, mid), (200, chain), (210, chain)])
            o += K.arrow([(200, chain), (210, chain)])
            o += K.arrow([(200, mid), (200, bypass), (210, bypass)])
            o += K.box(212, chain - 15, 92, 30, "1×1 conv", "conv", None)
            o += K.box(212, bypass - 15, 92, 30, "1×1 conv", "conv", None)
            o += K.text(258, mid + 2, "two projections", "xs")
            x0 = 304
            for j, x in enumerate((340, 480)):
                o += K.arrow([(x0, chain), (x - 2, chain)])
                o += _box(x, chain - 16, 110, 32, f"pair {j + 1}", "mix", "residual pair")
                x0 = x + 110
            o += _dot(626, chain)
            o += K.arrow([(x0, chain), (CAT - 2, chain)])
            o += K.text(626, chain - 24, "the chain's last map, first", "xs")
            o += K.arrow([(304, bypass), (CAT - 2, bypass)])
            o += K.text(512, bypass - 8, "bypass, last", "xs")
        else:
            # Whole: one entry conv, all of it the chain's input; its taps are a pooling pyramid.
            bus, chain = r + 26, r + 74
            o += K.arrow([(194, mid), (210, mid)])
            o += _box(212, mid - 22, 92, 44, "entry", "conv", "1×1 conv")
            o += _wire([(304, mid), (318, mid), (318, chain), (336, chain)])
            taps = [336]
            for x in (350, 458, 566):
                o += K.arrow([(taps[-1], chain), (x - 2, chain)])
                o += _box(x, chain - 16, 88, 32, "max pool", "pool", "5×5, stride 1")
                taps.append(x + 102)
                o += _wire([(x + 88, chain), (x + 102, chain)])
            for x, label in zip(taps, ["c", "sees 5×5", "sees 9×9", "sees 13×13"]):
                o += _wire([(x, chain), (x, bus)]) + _dot(x, chain)
                o += K.text(x, chain + 24, label, "xs")
            o += K.arrow([(taps[0], bus), (CAT - 2, bus)])
            o += K.text(690, bus - 8, "4 maps of h", "xs", "end")
    o += K.text(480, H - 12, "dots are the maps kept; top to bottom at the cat is the concatenation's order; the chain keeps "
                "its input's size", "sm")
    return K.svg(W, H, o, "Three aggregations")


def _merge(x, y, sym):
    """A merge: a circle holding its symbol (`+` for an add, `cat` for a concatenation)."""
    return f'<circle cx="{x}" cy="{y}" r="13" class="add"/>' + K.text(x, y + 1, sym, "ttl" if sym == "+" else "xs")


def _level(x, y, side, label, cls="b conv"):
    """A level: a square of `side` centred on (x, y), its label below it."""
    return K.rect(x - side / 2, y - side / 2, side, side, cls, 2) + K.text(x, y + side / 2 + 10, label, "xs")


def _pass_step(o, mx, fuse, tap, y_from, y, resample, fuse_label, sym, carry=None):
    """One step of a pass on the level at `y`, carried from the level at `y_from`: the carried result is tapped at
    `tap`, resampled on the elbow between the two levels, (run through `carry`,) and merged at `mx`; then fused."""
    up = y_from > y
    mid = (y_from + y) / 2
    end = y + 13 if up else y - 13
    o += K.arrow([(tap, y_from), (tap, mid), (mx, mid), (mx, end)], hi=True)
    label, k, w = resample
    rx = tap - 14 - w
    o += K.box(rx, mid - 13, w, 26, label, k)
    if carry:
        cw = rx - mx - 22
        o += K.rect(mx + 10, mid - 13, cw, 26, "cell", 6) + K.rect(mx + 10, mid - 13, cw, 26, "b slot", 6)
        o += K.text(mx + 10 + cw / 2, mid, carry, "xs")
    o += _merge(mx, y, sym)
    o += K.arrow([(mx + 13, y), (fuse[0] - 2, y)])
    label, k, sub = fuse_label
    o += _box(fuse[0], y - 20, fuse[1], 40, label, k, sub) if sub else K.box(fuse[0], y - 20, fuse[1], 40, label, k)
    return o


def pyramid_passes():
    W, H = 960, 404
    ROWS = [96, 206, 316]  # coarsest (stride 32) at the top
    SIDES = [18, 28, 40]
    STRIDES = ["stride 32", "stride 16", "stride 8"]
    LAT, LW = 132, 84
    TD_MX, TD_FUSE, TD_TAP = 270, (300, 118), 468
    BU_MX, BU_FUSE, BU_TAP = 548, (578, 118), 746
    OUT = 826
    o = ""
    for x, (title, sub) in [(46, ("levels", "the backbone's taps")), (LAT + LW / 2, ("laterals", "FPN: 1×1 conv · YOLO: none")),
                            (370, ("top-down pass", "coarsest → finest")), (648, ("bottom-up pass", "finest → coarsest")),
                            (OUT + 54, ("fused levels", "as many as it read"))]:
        o += K.text(x, 22, title, "ttl") + K.text(x, 40, sub, "xs")
    for i, y in enumerate(ROWS):
        o += _level(46, y, SIDES[i], STRIDES[i])
        o += K.arrow([(46 + SIDES[i] / 2 + 4, y), (LAT - 2, y)])
        o += K.rect(LAT, y - 16, LW, 32, "b slot", 6) + K.text(LAT + LW / 2, y, "lateral", "sm")
        # Into the top-down pass: the coarsest passes through, the others meet their merge.
        if i == 0:
            o += _wire([(LAT + LW, y), (BU_MX - 30, y)])
            o += K.text(TD_MX + 90, y - 10, "passes through", "xs")
        else:
            o += K.arrow([(LAT + LW, y), (TD_MX - 15, y)])
            o += _wire([(TD_FUSE[0] + TD_FUSE[1], y), (TD_TAP, y)])
        # Into the bottom-up pass: the finest passes through.
        if i == 2:
            o += _wire([(TD_TAP, y), (BU_TAP, y)])
            o += K.text(BU_MX + 90, y + 12, "passes through", "xs")
        elif i == 0:
            o += K.arrow([(BU_MX - 30, y), (BU_MX - 15, y)])
        else:
            o += K.arrow([(TD_TAP, y), (BU_MX - 15, y)])
        if i < 2:
            o += _wire([(BU_FUSE[0] + BU_FUSE[1], y), (BU_TAP, y)])
        o += K.arrow([(BU_TAP, y), (OUT + 54 - SIDES[i] / 2 - 4, y)])
        o += _level(OUT + 54, y, SIDES[i], STRIDES[i], "b mix")
    fuse = ("fuse", "mix", "aggregation")
    for i in (1, 2):
        o = _pass_step(o, TD_MX, TD_FUSE, TD_TAP, ROWS[i - 1], ROWS[i], ("nearest ×2", "pool", 104), fuse, "cat")
    for i in (1, 0):
        o = _pass_step(o, BU_MX, BU_FUSE, BU_TAP, ROWS[i + 1], ROWS[i], ("3×3 conv, stride 2", "conv", 124), fuse, "cat")
    o += K.text(480, H - 34, "each step: y = fuse(merge(resample(carried), level)), the carried level highlighted; a pass of n "
                "levels has n − 1 steps", "sm")
    o += K.text(480, H - 14, "cat: the carried level's channels first · FPN: the laterals and the top-down pass, adding · "
                "PAN: both passes, adding", "sm")
    return K.svg(W, H, o, "Two passes over three levels")


def dpt_refine():
    W, H = 960, 482
    ROWS = [104, 192, 280, 368]  # coarsest (2p) at the top
    SIDES = [14, 20, 28, 38]
    STRIDES = ["2p", "p", "p / 2", "p / 4"]
    RESAMPLES = [("3×3 conv, stride 2", "conv"), None, ("×2 transposed conv", "conv"), ("×4 transposed conv", "conv")]
    VIT, PROJ, RES, LVL, LAT, LW = 44, 92, 176, 346, 384, 150
    MX, FUSE, TAP, OUT = 574, (604, 130), 766, 832
    o = ""
    for x, (title, sub) in [(VIT, ("ViT layers", "four taps")), (198, ("reassemble", "project, then resample")),
                            (LVL, ("levels", "")), (LAT + LW / 2, ("laterals", "to the fusion's width")),
                            (672, ("top-down pass", "resize, add, fuse")), (OUT, ("fused levels", "own strides"))]:
        o += K.text(x, 22, title, "ttl") + (K.text(x, 40, sub, "xs") if sub else "")
    for i, y in enumerate(ROWS):
        # A tapped layer, all at the patch stride.
        o += _level(VIT, y, 24, "stride p")
        o += K.arrow([(VIT + 16, y), (PROJ - 2, y)])
        o += K.box(PROJ, y - 15, 64, 30, "1×1 conv", "conv")
        if RESAMPLES[i]:
            label, k = RESAMPLES[i]
            o += K.arrow([(PROJ + 64, y), (RES - 2, y)])
            o += K.box(RES, y - 15, 128, 30, label, k)
            o += K.arrow([(RES + 128, y), (LVL - SIDES[i] / 2 - 4, y)])
        else:
            o += K.arrow([(PROJ + 64, y), (LVL - SIDES[i] / 2 - 4, y)])
            o += K.text(RES + 64, y - 10, "none", "xs")
        o += _level(LVL, y, SIDES[i], STRIDES[i], "b mix")
        o += K.arrow([(LVL + SIDES[i] / 2 + 4, y), (LAT - 2, y)])
        sub = "3×3 conv · RCU · 1×1 conv" if i == 0 else "3×3 conv · RCU"
        o += _box(LAT, y - 20, LW, 40, "lateral", "mix", sub)
        if i == 0:
            o += _wire([(LAT + LW, y), (TAP, y)])
            o += K.text(MX + 98, y - 10, "passes through", "xs")
        else:
            o += K.arrow([(LAT + LW, y), (MX - 15, y)])
            o += _wire([(FUSE[0] + FUSE[1], y), (TAP, y)])
        o += K.arrow([(TAP, y), (OUT - SIDES[i] / 2 - 4, y)])
        o += _level(OUT, y, SIDES[i], STRIDES[i], "b mix")
    for i in (1, 2, 3):
        o = _pass_step(o, MX, FUSE, TAP, ROWS[i - 1], ROWS[i], ("bilinear resize", "pool", 98), ("fuse", "mix", "RCU · 1×1 conv"),
                       "+", carry="carry")
    o += K.arrow([(OUT + 24, ROWS[3]), (OUT + 44, ROWS[3])])
    o += K.text(OUT + 48, ROWS[3] - 7, "the head", "xs", "start") + K.text(OUT + 48, ROWS[3] + 7, "upsamples ×2", "xs", "start")
    o += K.text(480, H - 54, "RCU, a residual conv unit: x + conv(act(conv(act(x)))), each conv 3×3 · a resize goes to the size "
                "of the level it meets", "sm")
    o += K.text(480, H - 34, "the dashed carry slot is empty in DPT; Video Depth Anything puts a frame attention in the upper two",
                "sm")
    o += K.text(480, H - 14, "DPT's block runs its 1×1 out-conv after its upsample; here each fuse ends in it, before the next "
                "resize: equal but for rounding", "sm")
    return K.svg(W, H, o, "DPT's reassemble and refine")
