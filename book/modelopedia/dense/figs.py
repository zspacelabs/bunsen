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


def _bins(mean, spread, n=16):
    """A distribution over the distances 0 … n − 1: two neighbours sharing the mass for a sharp edge (spread 0), else
    a discretized bell around `mean`; returns the probabilities and their expectation."""
    if spread == 0:
        lo = int(mean)
        p = [0.0] * n
        p[lo], p[lo + 1] = lo + 1 - mean, mean - lo
    else:
        p = [2.718281828 ** (-((i - mean) / spread) ** 2 / 2) for i in range(n)]
    total = sum(p)
    p = [v / total for v in p]
    return p, sum(i * v for i, v in enumerate(p))


def box_decode():
    W, H = 960, 336
    CELL, GX, GY, COLS, ROWS = 32, 56, 40, 10, 7
    I, J = 3, 4  # the point's cell
    o = ""
    # The level's grid, the point's cell, the point.
    o += K.text(GX + COLS * CELL / 2, 18, "a level at stride s", "ttl")
    o += K.rect(GX + J * CELL, GY + I * CELL, CELL, CELL, "on3")
    for c in range(COLS + 1):
        o += f'<path d="M{GX + c * CELL},{GY} L{GX + c * CELL},{GY + ROWS * CELL}" class="grid"/>'
    for r in range(ROWS + 1):
        o += f'<path d="M{GX},{GY + r * CELL} L{GX + COLS * CELL},{GY + r * CELL}" class="grid"/>'
    px, py = GX + (J + 0.5) * CELL, GY + (I + 0.5) * CELL
    # The four sides: a sharp edge for three, a spread one at the bottom.
    sides = [("left", "l", 2.3, 0), ("top", "t", 1.6, 0), ("right", "r", 2.7, 0), ("bottom", "b", 2.4, 0.9)]
    dists = {}
    for name, sym, mean, spread in sides:
        dists[name] = _bins(mean, spread)
    l, t, r, b = (dists[k][1] for k in ("left", "top", "right", "bottom"))
    x1, y1, x2, y2 = px - l * CELL, py - t * CELL, px + r * CELL, py + b * CELL
    o += K.arrow([(x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1)], hi=True, head=False)
    for (name, sym, _, _), end, lab in zip(sides, [(x1 + 3, py), (px, y1 + 3), (x2 - 3, py), (px, y2 - 3)],
                                         [(px - l * CELL / 2, py - 9), (px + 9, py - t * CELL / 2),
                                          (px + r * CELL / 2, py - 9), (px + 9, py + b * CELL / 2)]):
        o += K.arrow([(px, py), end])
        o += K.text(*lab, sym, "mt")
    o += _dot(px, py)
    o += K.text(px + 10, py + 12, "(x, y)", "xs", "start")
    o += K.text(GX + COLS * CELL / 2, GY + ROWS * CELL + 14, "the point: its cell's centre, ((j + ½)·s, (i + ½)·s)", "xs")
    o += K.text(GX + COLS * CELL / 2, GY + ROWS * CELL + 28, "the box: (x − l·s, y − t·s, x + r·s, y + b·s)", "xs")
    # Each side's distribution over 0 … 15 cells, its expectation marked.
    o += K.text(700, 18, "the box tower: per side, 16 logits → softmax → expectation", "ttl")
    HW, HH, BW = 192, 64, 12
    for k, (name, sym, mean, spread) in enumerate(sides):
        p, e = dists[name]
        hx, hy = 478 + (k % 2) * 246, 60 + (k // 2) * 130
        top = max(p)
        for i, v in enumerate(p):
            h = HH * v / top
            if h > 0.2:
                o += K.rect(hx + i * BW + 1.5, hy + HH - h, BW - 3, h, "on2")
        o += f'<path d="M{hx},{hy + HH} L{hx + 16 * BW},{hy + HH}" class="line"/>'
        for i in (0, 5, 10, 15):
            o += K.text(hx + i * BW + BW / 2, hy + HH + 10, str(i), "xs")
        ex = hx + e * BW + BW / 2
        o += K.arrow([(ex, hy - 4), (ex, hy + HH)], hi=True, head=False)
        o += K.text(ex + 4, hy - 4, f"{sym} = {e:.1f}", "xs", "start")
        o += K.text(hx, hy - 20, name, "sm", "start")
        note = "a sharp edge: two bins share it" if spread == 0 else "an unsure edge: spread"
        o += K.text(hx + 8 * BW, hy + HH + 24, note, "xs")
    o += K.text(480, H - 14, "d = Σ i · softmax(z)ᵢ over i = 0 … n − 1, in cells, times the stride in pixels · YOLOv8 and YOLO11: "
                "n = 16 · YOLO26: the distance itself", "sm")
    return K.svg(W, H, o, "A grid point's box, from four distributions")


def _iou(a, b):
    """Two boxes' intersection over union, each (x1, y1, x2, y2)."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h)


def suppression_rounds():
    W, H = 960, 330
    names = "ABCDE"
    scores = [0.92, 0.88, 0.81, 0.74, 0.66]
    # Five boxes of one class in a chain: each overlaps the next above the threshold, and no other.
    BX, BY, BW, BH, STEP, DROP = 30, 84, 160, 120, 34, 16
    boxes = [(BX + i * STEP, BY + i * DROP, BX + i * STEP + BW, BY + i * DROP + BH) for i in range(5)]
    THRESHOLD = 0.5
    n = len(boxes)
    S = [[i < j and _iou(boxes[i], boxes[j]) > THRESHOLD for j in range(n)] for i in range(n)]
    assert all(S[i][j] == (j == i + 1) for i in range(n) for j in range(n)), "the chain: each box suppresses the next only"
    # The rounds, from every candidate kept, to the fixed point; and greedy NMS, to check it.
    rounds = [[True] * n]
    while True:
        k = rounds[-1]
        nxt = [not any(k[i] and S[i][j] for i in range(n)) for j in range(n)]
        rounds.append(nxt)
        if nxt == k:
            break
    greedy = []
    for j in range(n):
        greedy.append(not any(greedy[i] and S[i][j] for i in range(j)))
    assert rounds[-1] == greedy
    o = ""
    # The candidates on the image.
    o += K.text(BX + (BW + 4 * STEP) / 2, 22, "five candidates of one class", "ttl")
    o += K.text(BX + (BW + 4 * STEP) / 2, 40, f"each overlaps the next by more than {THRESHOLD}", "xs")
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        o += K.arrow([(x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1)], hi=greedy[i], head=False)
        # Top left, clear of the next box's edges; the last box's bottom right, clear of the first's.
        label = f"{names[i]} {scores[i]:.2f}".replace("0.", ".")
        o += K.text(x1 + 4, y1 + 9, label, "xs", "start") if i < n - 1 else K.text(x2 - 4, y2 - 8, label, "xs", "end")
    o += K.text(BX + (BW + 4 * STEP) / 2, 288, "kept by greedy NMS: highlighted", "xs")
    # The suppression matrix.
    MX, MY, C = 362, 84, 30
    o += K.text(MX + n * C / 2, 22, "suppression matrix S", "ttl")
    o += K.text(MX + n * C / 2, 40, "Sᵢⱼ: i better, same class, overlapping j", "xs")
    for j in range(n):
        o += K.text(MX + j * C + C / 2, MY - 12, names[j], "sm")
    for i in range(n):
        o += K.text(MX - 12, MY + i * C + C / 2, names[i], "sm")
        for j in range(n):
            o += K.rect(MX + j * C, MY + i * C, C, C, "cell" if i < j else "grid")
            if S[i][j]:
                o += K.rect(MX + j * C + 6, MY + i * C + 6, C - 12, C - 12, "on", 2)
    o += K.text(MX + n * C / 2, MY + n * C + 16, "row i suppresses column j", "xs")
    o += K.text(MX + n * C / 2, MY + n * C + 30, "below the diagonal: never", "xs")
    # The rounds.
    RX, RY, RC, RH = 612, 84, 40, 30
    o += K.text(RX + 40 + n * RC / 2, 22, "rounds: kₜ₊₁ = c ∧ ¬(kₜ S > 0)", "ttl")
    o += K.text(RX + 40 + n * RC / 2, 40, "start with every candidate kept", "xs")
    for j in range(n):
        o += K.text(RX + 40 + j * RC + RC / 2, RY - 12, names[j], "sm")
    for t, kept in enumerate(rounds):
        y = RY + t * RH
        o += K.text(RX + 30, y + RH / 2, f"round {t}" if t else "start", "xs", "end")
        for j in range(n):
            x = RX + 40 + j * RC
            o += K.rect(x, y, RC, RH, "cell")
            if j < t:
                o += K.rect(x, y, RC, RH, "on3")
            if kept[j]:
                o += _dot(x + RC / 2, y + RH / 2)
    last = RY + (len(rounds) - 1) * RH
    o += K.text(RX + 44 + n * RC, last + RH / 2, "= round 4: fixed", "xs", "start")
    o += K.text(RX + 44 + n * RC, RY + RH + RH / 2, "one round alone", "xs", "start")
    o += K.text(RX + 44 + n * RC, RY + RH + RH / 2 + 12, "removes too many", "xs", "start")
    o += K.text(480, H - 14, "a dot is a kept candidate · shaded: decisions already final, one more each round · the fixed "
                "point is greedy NMS's result: A, C, E", "sm")
    return K.svg(W, H, o, "Suppression rounds over a chain of five boxes")


def _heat(x, y, grid, cell, cls, levels=4):
    """A map of values in [0, 1] as cells of `cls`, shaded in `levels` steps: one path per step, each row's runs of
    equal shade merged, so a figure of many maps stays small."""
    o = ""
    for level in range(1, levels + 1):
        d = ""
        for i, row in enumerate(grid):
            j = 0
            while j < len(row):
                if round(row[j] * levels) != level:
                    j += 1
                    continue
                start = j
                while j < len(row) and round(row[j] * levels) == level:
                    j += 1
                d += f"M{x + start * cell},{y + i * cell}h{(j - start) * cell}v{cell}h-{(j - start) * cell}z"
        if d:
            o += f'<path d="{d}" class="{cls}" style="stroke:none" opacity="{level / levels:.2f}"/>'
    return o


def _outline(x, y, w, h, hi=False):
    """A box's outline, without a fill."""
    return K.arrow([(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)], hi=hi, head=False)


def mask_assembly():
    W, H = 960, 356
    N, CELL = 24, 4
    SIDE = N * CELL
    # Two touching objects, A and B, as ellipses (centre, radii) over the unit square.
    objects = {"A": (0.33, 0.56, 0.17, 0.30), "B": (0.69, 0.50, 0.17, 0.27)}

    def blob(u, v, e):
        cx, cy, rx, ry = e
        return min(1.0, max(0.0, 3 * (1 - ((u - cx) / rx) ** 2 - ((v - cy) / ry) ** 2)))

    def protos(u, v):
        fg = max(blob(u, v, e) for e in objects.values())
        left = 1 / (1 + 2.718281828 ** (14 * (u - 0.5)))
        return [fg, left, 1 - left, 1 - fg]

    centres = [[((j + 0.5) / N, (i + 0.5) / N) for j in range(N)] for i in range(N)]
    P = [[[protos(u, v)[k] for u, v in row] for row in centres] for k in range(4)]
    coefficients = {"A": [2.0, 0.5, -2.2, -1.5], "B": [2.0, -2.2, 0.5, -1.5]}
    o = ""
    # The prototypes: one set for the image.
    o += K.text(118, 20, "prototypes P: one set per image", "ttl")
    o += K.text(118, 38, "k = 4 here, 32 in YOLO26; drawn by hand", "xs")
    for k in range(4):
        px, py = 20 + (k % 2) * (SIDE + 6), 62 + (k // 2) * (SIDE + 26)
        o += K.rect(px, py, SIDE, SIDE, "cell") + _heat(px, py, P[k], CELL, "on2")
        o += K.text(px + SIDE / 2, py + SIDE + 11, f"P{'₁₂₃₄'[k]}", "xs")
    o += K.text(118, 312, "a map head's output, at stride 4", "xs")
    # Per detection: its coefficients, the combination, its sign, the cut.
    heads = [("coefficients c", 290), ("c · P", 430), ("σ(c · P) > ½", 580), ("cut to the box", 730)]
    for label, cx in heads:
        o += K.text(cx + (50 if cx == 290 else SIDE / 2), 20, label, "ttl")
    o += K.text(340, 38, "one vector per detection", "xs")
    o += K.text(478, 38, "logits: + blue, − grey", "xs")
    o += K.text(628, 38, "sign of the logit = sigmoid > ½", "xs")
    o += K.text(778, 38, "the instance mask", "xs")
    for r, (name, c) in enumerate(coefficients.items()):
        y0 = 62 + r * (SIDE + 26)
        cx0, cy0, rx, ry = objects[name]
        box = [cx0 - rx, cy0 - ry, cx0 + rx, cy0 + ry]
        z = [[sum(a * p for a, p in zip(c, protos(u, v))) for u, v in row] for row in centres]
        top = max(abs(v) for row in z for v in row)
        pos = [[v > 0 for v in row] for row in z]
        cut = [[pos[i][j] and box[0] <= u < box[2] and box[1] <= v < box[3] for j, (u, v) in enumerate(row)]
               for i, row in enumerate(centres)]
        # The figure's point: the combination reaches past the box, onto the other object, and the cut removes it.
        assert sum(map(sum, pos)) > sum(map(sum, cut)) > 0
        o += K.text(272, y0 + SIDE / 2, name, "ttl", "end")
        # The coefficients as signed bars, one per prototype.
        base = y0 + SIDE / 2
        o += f'<path d="M290,{base} L390,{base}" class="line"/>'
        for k, a in enumerate(c):
            h = 18 * a
            o += K.rect(296 + k * 24, min(base, base - h), 16, abs(h), "on2" if a > 0 else "off")
            o += K.text(304 + k * 24, base + (12 if a > 0 else -12), f"{a:+.1f}".replace("-", "−"), "xs")
            o += K.text(304 + k * 24, y0 + SIDE + 4, f"c{'₁₂₃₄'[k]}", "xs")
        o += K.arrow([(398, base), (424, base)])
        # The combination, signed.
        hx = 430
        o += K.rect(hx, y0, SIDE, SIDE, "cell")
        o += _heat(hx, y0, [[max(0, v) / top for v in row] for row in z], CELL, "on2", 6)
        o += _heat(hx, y0, [[max(0, -v) / top for v in row] for row in z], CELL, "off", 6)
        o += K.arrow([(hx + SIDE + 6, base), (574, base)])
        # Its sign, the box over it; then the cut.
        bx, by, bw, bh = (box[0] * SIDE, box[1] * SIDE, (box[2] - box[0]) * SIDE, (box[3] - box[1]) * SIDE)
        o += K.rect(580, y0, SIDE, SIDE, "cell") + _heat(580, y0, [[float(b) for b in row] for row in pos], CELL, "on2", 1)
        o += _outline(580 + bx, y0 + by, bw, bh, hi=True)
        o += K.arrow([(580 + SIDE + 6, base), (724, base)])
        o += K.rect(730, y0, SIDE, SIDE, "cell") + _heat(730, y0, [[float(b) for b in row] for row in cut], CELL, "on", 1)
        o += _outline(730 + bx, y0 + by, bw, bh, hi=True)
        spill = "B" if name == "A" else "A"
        o += K.text(850, y0 + SIDE / 2 - 8, f"{name}'s box removes", "xs", "start")
        o += K.text(850, y0 + SIDE / 2 + 6, f"what spills onto {spill}", "xs", "start")
    o += K.text(480, H - 14, "the same prototypes, two coefficient vectors: each detection's own combination, thresholded at 0 "
                "and cut to its box", "sm")
    return K.svg(W, H, o, "Two instance masks from one set of prototypes")


def class_resize():
    W, H = 960, 312
    S, CELLS = 8, 8  # the map's stride, and its cells along the row
    X0, PX = 160, 10  # the row's left edge, and one input pixel's width
    n = S * CELLS
    # Three classes' logits at the cells' centres, along one row of a stride-8 map.
    classes = [("road", [2.0, 1.8, 1.2, 0.3, -0.6, -1.0, -0.8, -1.2], "curve", "on2"),
               ("car", [-0.5, 0.0, 0.9, 1.3, 1.6, 0.8, -0.2, -0.8], "curve2", "on"),
               ("sky", [-1.0, -1.2, -0.9, -0.6, 0.1, 1.0, 1.5, 1.8], "ar dash", "off")]

    def resized(z, p):
        """Pixel p's logit: half-pixel bilinear from the cells, the edges held."""
        t = min(max((p + 0.5) / S - 0.5, 0), CELLS - 1)
        i = min(int(t), CELLS - 2)
        return z[i] + (t - i) * (z[i + 1] - z[i])

    def argmax(values):
        return max(range(len(values)), key=lambda k: values[k])

    coarse = [argmax([z[p // S] for _, z, _, _ in classes]) for p in range(n)]
    fine = [argmax([resized(z, p) for _, z, _, _ in classes]) for p in range(n)]
    assert coarse != fine, "the figure's point: the two orders label some pixels differently"
    o = ""
    # The logits: the samples at the cells' centres, and their bilinear resize to every pixel.
    TOP, UNIT = 96, 24  # logit 0's height, and one logit's
    o += K.text(X0 + n * PX / 2, 18, "one row of a class map at stride 8: three classes' logits", "ttl")
    for c in range(CELLS + 1):
        o += f'<path d="M{X0 + c * S * PX},{TOP - 2.2 * UNIT} L{X0 + c * S * PX},{TOP + 1.5 * UNIT}" class="grid"/>'
    o += f'<path d="M{X0},{TOP} L{X0 + n * PX},{TOP}" class="line"/>'
    o += K.text(X0 - 8, TOP, "0", "xs", "end")
    for (name, z, curve, _), at in zip(classes, (1, 4, 7)):
        pts = " L".join(f"{X0 + (p + 0.5) * PX:.1f},{TOP - UNIT * resized(z, p):.1f}" for p in range(n))
        o += f'<path d="M{pts}" class="{curve}"/>'
        for c, v in enumerate(z):
            o += _dot(X0 + (c + 0.5) * S * PX, TOP - UNIT * v)
        o += K.text(X0 + (at + 0.5) * S * PX, TOP - UNIT * z[at] - 12, name, "sm")
    o += K.text(X0 - 8, TOP - 2 * UNIT, "logit", "xs", "end")
    o += K.text(X0 + n * PX / 2, TOP + 1.5 * UNIT + 14, "a dot: the map's logit at a cell's centre · a line: the logit "
                "resized to each input pixel", "xs")

    # The two labelings, pixel by pixel.
    def strip(y, labels, title, note):
        s = K.text(X0 - 8, y + 9, title, "sm", "end") + K.text(X0 + n * PX + 8, y + 9, note, "xs", "start")
        for p, k in enumerate(labels):
            s += K.rect(X0 + p * PX, y, PX, 18, classes[k][3])
        for c in range(CELLS + 1):
            s += f'<path d="M{X0 + c * S * PX},{y - 3} L{X0 + c * S * PX},{y + 21}" class="line"/>'
        return s

    o += strip(170, coarse, "argmax, then ×8", "edges on the cells")
    o += strip(204, fine, "resize, then argmax", "edges where lines cross")
    for p in range(n):
        if coarse[p] != fine[p]:
            o += K.rect(X0 + p * PX + 2, 230, PX - 4, 4, "hi-t")
    o += K.text(X0 + n * PX / 2, 246, "marked: the pixels the two orders label differently", "xs")
    legend = "  ·  ".join(f"{name}: {'blue' if k == 0 else 'orange' if k == 1 else 'grey'}" for k, (name, *_)
                          in enumerate(classes))
    o += K.text(X0 + n * PX / 2, 266, legend, "xs")
    o += K.text(480, H - 14, "bilinear interpolation is linear, so the edge between two classes is where the resized "
                "difference of their logits crosses 0", "sm")
    return K.svg(W, H, o, "Resize, then argmax")


def _plot(x0, y0, w, h, xs, ys, f, cls="curve", n=120):
    """f over [xs[0], xs[1]] as a path in the box (x0, y0, w, h), its values over [ys[0], ys[1]] (bottom to top)."""
    px = lambda x: x0 + (x - xs[0]) / (xs[1] - xs[0]) * w
    py = lambda y: y0 + h - (y - ys[0]) / (ys[1] - ys[0]) * h
    pts = [(xs[0] + (xs[1] - xs[0]) * k / n) for k in range(n + 1)]
    d = " L".join(f"{px(x):.1f},{py(f(x)):.1f}" for x in pts)
    return f'<path d="M{d}" class="{cls}"/>', px, py


def depth_tails():
    import math
    W, H = 960, 288
    PW, PH, TOP = 250, 150, 56
    o = ""
    sigmoid = lambda x: 1 / (1 + math.exp(-x))
    lo, hi = math.exp(-4), math.exp(5)
    assert abs(lo - 0.018) < 5e-4 and abs(hi - 148) < 0.5, "the labels' rounding"
    panels = [
        (60, "YOLO26: exp(clamp(x, −4, 5))", (-6, 7), (-2, 2.5),
         lambda x: math.log10(math.exp(min(max(x, -4), 5))), [(-4, "−4"), (0, "0"), (5, "5")],
         [(-2, "0.01 m"), (-1, "0.1"), (0, "1"), (1, "10"), (2, "100 m")]),
        (375, "Depth Anything V2, indoor: 20 · σ(x)", (-6, 6), (0, 24), lambda x: 20 * sigmoid(x),
         [(-5, "−5"), (0, "0"), (5, "5")], [(0, "0 m"), (10, "10"), (20, "20 m")]),
        (690, "max(0, x): a ReLU", (-3, 6), (0, 6.6), lambda x: max(0.0, x),
         [(-2, "−2"), (0, "0"), (5, "5")], [(0, "0"), (5, "5")]),
    ]
    for x0, title, xs, ys, f, xticks, yticks in panels:
        curve, px, py = _plot(x0, TOP, PW, PH, xs, ys, f)
        o += K.text(x0 + PW / 2, TOP - 26, title, "ttl")
        o += f'<path d="M{x0},{TOP} L{x0},{TOP + PH} L{x0 + PW},{TOP + PH}" class="line"/>'
        for v, label in xticks:
            o += f'<path d="M{px(v):.1f},{TOP + PH} L{px(v):.1f},{TOP + PH + 4}" class="line"/>'
            o += K.text(px(v), TOP + PH + 13, label, "xs")
        for v, label in yticks:
            o += f'<path d="M{x0 - 4},{py(v):.1f} L{x0},{py(v):.1f}" class="line"/>'
            o += K.text(x0 - 7, py(v), label, "xs", "end")
        o += K.text(x0 + PW + 6, TOP + PH, "x", "mt", "start")
        if xs == (-6, 7):
            for v in (-4, 5):
                o += f'<path d="M{px(v):.1f},{TOP} L{px(v):.1f},{TOP + PH}" class="grid"/>'
            o += curve
            o += K.text(px(-3.2), py(f(-4)), "e⁻⁴ ≈ 0.018 m", "xs", "start")
            o += K.text(px(4.2), py(f(5)), "e⁵ ≈ 148 m", "xs", "end")
            o += K.text(x0 + PW / 2, TOP + PH + 30, "log-depth, clamped: a line between the ends, flat outside", "sm")
        elif xs == (-6, 6):
            o += f'<path d="M{x0},{py(20):.1f} L{x0 + PW},{py(20):.1f}" class="ar dash"/>'
            o += curve
            o += K.text(x0 + 6, py(20) - 9, "the bound: m = 20 m", "xs", "start")
            o += K.text(x0 + PW / 2, TOP + PH + 30, "metres in (0, m): saturates, never passes it", "sm")
        else:
            o += curve
            o += K.text(x0 + PW / 2, TOP + PH + 30, "0 below 0, no top", "sm")
            o += K.text(x0 + 8, TOP + 14, "relative: inverse depth, 0 the farthest", "xs", "start")
            o += K.text(x0 + 8, TOP + 28, "metric: metres, 0 at the camera", "xs", "start")
    o += K.text(480, H - 34, "the depth each head gives for its last conv's value x: an exponential of the clamped log-depth "
                "(a = 1, b = 0), a sigmoid times the largest depth, a ReLU", "sm")
    o += K.text(480, H - 16, "the clamp and the sigmoid bound the depth on both sides; the ReLU bounds it below only", "sm")
    return K.svg(W, H, o, "Three tails of a depth head")


def depth_windows():
    FRAMES, KEYFRAMES, BLEND, WINDOWS = 32, [0, 12, 24, 25, 26, 27, 28, 29, 30, 31], 8, 3
    overlap = len(KEYFRAMES)
    align, step, held = overlap - BLEND, FRAMES - overlap, FRAMES - BLEND
    # Each window's inputs, as frames of the clip: the last window's at the keyframes, then new frames.
    windows = [list(range(FRAMES))]
    for _ in range(1, WINDOWS):
        last = windows[-1]
        windows.append([last[k] for k in KEYFRAMES] + list(range(last[-1] + 1, last[-1] + 1 + step)))
    # The frames each window makes final: the first's but its last `BLEND`; each later one's blended and new ones.
    finals = [windows[0][:held]] + [w[align:held] for w in windows[1:]]
    assert sum(finals, []) == list(range(WINDOWS * step + held - step)), "each frame final once, in order"
    assert all(w[0] == 0 for w in windows), "every window re-feeds the clip's first frame"
    assert [w[1] for w in windows[1:]] == [12, step + 12], "the second align frame: the last window's thirteenth"
    weights = [i / (BLEND - 1) for i in range(BLEND)]
    W, H = 960, 290
    X0, CW, RH = 112, 11, 18
    ROWS = [50, 112, 174]
    cx = lambda f: X0 + f * CW
    o = K.text(480, 18, f"a clip in windows of {FRAMES}: {align} frames to align on, {BLEND} to blend over, {step} new",
               "ttl")
    for w, (inputs, y) in enumerate(zip(windows, ROWS)):
        o += K.text(X0 - 16, y + RH / 2 - 5, f"window {w + 1}", "sm", "end")
        o += K.text(X0 - 16, y + RH / 2 + 8, f"{FRAMES} inputs", "xs", "end")
        for p, f in enumerate(inputs):
            o += K.rect(cx(f) + 1, y, CW - 2, RH, "cell", 1)
            if w > 0 and p < align:
                o += K.rect(cx(f) + 1, y, CW - 2, RH, "on", 1)
            elif w > 0 and p < overlap:
                o += K.rect(cx(f) + 1, y, CW - 2, RH, "on2", 1, f'style="fill-opacity:{weights[p - align]:.2f}"')
            elif p >= held:
                o += K.rect(cx(f) + 1, y, CW - 2, RH, "on2", 1, f'style="fill-opacity:{1 - weights[p - held]:.2f}"')
        first, last = finals[w][0], finals[w][-1]
        o += K.arrow([(cx(first) + 1, y + RH + 7), (cx(last + 1) - 1, y + RH + 7)], hi=True, head=False)
        o += K.text(cx(last + 1) - 2, y + RH + 17, f"final: {first} to {last}", "xs", "end")
    # The alignment: each later window's align frames onto the reference, frame 0 always the first window's.
    for w in range(1, WINDOWS):
        y = ROWS[w]
        o += K.arrow([(cx(0) - 1, y + RH / 2), (cx(0) - 6, y + RH / 2), (cx(0) - 6, ROWS[0] + RH / 2),
                      (cx(0) - 1, ROWS[0] + RH / 2)], hi=True)
        f = windows[w][1]
        o += K.arrow([(cx(f) + CW / 2, y - 1), (cx(f) + CW / 2, ROWS[w - 1] + RH + 2)], hi=True)
    for w in range(1, WINDOWS):
        o += K.text(cx(windows[w][1]) - 2, ROWS[w] - 12, "fit s, t", "xs", "end")
    # The clip's frames.
    ay = ROWS[-1] + RH + 34
    o += f'<path d="M{X0},{ay} L{cx(windows[-1][-1] + 1)},{ay}" class="line"/>'
    for f in (0, 12, 24, 32, 46, 54, 68, 75):
        o += f'<path d="M{cx(f) + CW / 2},{ay} L{cx(f) + CW / 2},{ay + 4}" class="line"/>'
        o += K.text(cx(f) + CW / 2, ay + 13, str(f), "xs")
    o += K.text(X0 - 16, ay + 6, "clip frame", "xs", "end")
    o += K.text(480, H - 34, "orange: re-fed to align on, each window fit by least squares onto the reference (frame 0 "
                "from window 1, the last window's thirteenth, aligned)", "sm")
    o += K.text(480, H - 16, "blue: blended, the earlier window's copy fading out as the later's fades in, weight i / 7",
                "sm")
    return K.svg(W, H, o, "A clip in windows")


def frame_attention():
    W, H = 960, 344
    T = 6
    o = K.text(480, 18, "a frame attention: each position's frames are a sequence; space and clips never mix", "ttl")
    # The clip: T maps, one behind the other, the same position marked in each.
    SIDE, DX, DY, X0, Y0 = 64, 14, 10, 30, 46
    for f in reversed(range(T)):
        x, y = X0 + f * DX, Y0 + f * DY
        o += K.rect(x, y, SIDE, SIDE, "b conv", 3)
    for f in range(T):
        o += f'<circle cx="{X0 + f * DX + 40}" cy="{Y0 + f * DY + 22}" r="3.5" class="dot"/>'
    o += K.text(X0 + (SIDE + (T - 1) * DX) / 2, Y0 + SIDE + (T - 1) * DY + 16, f"a clip: T maps of C × H × W (T = {T})", "sm")
    # One position's tokens, a sequence of T, every token attending to every other.
    TX, TY, TW = 330, 92, 46
    o += K.arrow([(X0 + SIDE + (T - 1) * DX + 12, TY), (TX - 8, TY)])
    o += K.text((X0 + SIDE + (T - 1) * DX + TX) / 2 + 6, TY - 12, "one position", "xs")
    for f in range(T):
        o += K.rect(TX + f * (TW + 10), TY - 14, TW, 28, "b io", 4) + K.text(TX + f * (TW + 10) + TW / 2, TY, f"frame {f}", "xs")
    for a in range(T):
        for b in range(a + 1, T):
            xa, xb = TX + a * (TW + 10) + TW / 2, TX + b * (TW + 10) + TW / 2
            o += f'<path d="M{xa},{TY + 16} Q{(xa + xb) / 2},{TY + 16 + 9 * (b - a)} {xb},{TY + 16}" class="line"/>'
    o += K.text(TX + T * (TW + 10) / 2 - 5, TY + 76, "T tokens of width C, each attending to every frame of its clip, earlier "
                "and later", "xs")
    o += K.text(TX + T * (TW + 10) / 2 - 5, TY - 30, "clips · H · W such sequences, each attended alone", "sm")
    # The block, left to right, its residuals drawn over it.
    CY, BH, DXB = 272, 36, 48
    o += K.text(14 + DXB, CY, "x", "mt", "start")
    o += K.arrow([(26 + DXB, CY), (40 + DXB, CY)])
    steps = [("group norm", "norm", 78), ("linear in", "conv", 66), ("layer norm", "norm", 74), ("+ P", None, 0),
             ("attention", "attn", 82), ("+", None, 0), ("layer norm", "norm", 74), ("GEGLU", "mix", 66), ("+", None, 0),
             ("linear out", "conv", 70), ("+", None, 0)]
    x, at = 42 + DXB, {}
    for i, (label, k, w) in enumerate(steps):
        if k is None:
            at[i] = x + 13
            o += _merge(x + 13, CY, "+")
            if label == "+ P":
                o += K.text(x + 13, CY + 26, "table P", "xs")
            x += 26
        else:
            at[i] = x
            o += K.box(x, CY - BH / 2, w, BH, label, k)
            x += w
        if i < len(steps) - 1:
            o += K.arrow([(x, CY), (x + 14, CY)])
            x += 16
    o += K.arrow([(x, CY), (x + 16, CY)]) + K.text(x + 22, CY, "y", "mt", "start")
    # The residuals: around each attention sublayer, around the feed-forward, around the whole block.
    for src, dst, lift, label in [(2, 5, 32, "an attention sublayer, × 2: its own norm, one table"), (6, 8, 32, "feed-forward"),
                                  (None, 10, 58, "the input added back")]:
        x0 = (at[src] - 8) if src is not None else 32 + DXB
        o += K.arrow([(x0, CY), (x0, CY - lift), (at[dst], CY - lift), (at[dst], CY - 14)], hi=src is None)
        o += K.text((x0 + at[dst]) / 2, CY - lift - 9, label, "xs")
    o += K.text(480, H - 12, "the table P, a row of sinusoids per frame, is added to each attention's normed input, not to "
                "the tokens the attention's output adds to", "sm")
    return K.svg(W, H, o, "A frame attention")


def frame_stream():
    FRAMES, GAP = 32, 41
    KEYFRAMES, STEP = [0, 12, 24, 25, 26, 27, 28, 29, 30, 31], 22
    # Upstream's list: the first frame's cache as FRAMES copies, then each frame's appended, the second entry dropped
    # once a frame's index plus FRAMES passes GAP + 1. Each frame reads the first two and the last FRAMES - 3.
    seqs, caches = {}, []
    for k in range(64):
        history = (caches[:2] + caches[len(caches) - (FRAMES - 3):]) if caches else []
        seqs[k] = history + [k]
        caches = [k] * FRAMES if not caches else caches + [k]
        if k + FRAMES > GAP + 1:
            caches.pop(1)
        assert len(caches) <= GAP + 1, "at most gap + 1 caches held"
    for k in range(GAP + 1, 64):
        assert seqs[k] == [0, k - GAP] + list(range(k - FRAMES + 3, k + 1)), "steady state: first, far, last, itself"
    # The gap is the farthest a window's last frame lies from its second keyframe.
    windows = [list(range(FRAMES))]
    for _ in range(3):
        windows.append([windows[-1][p] for p in KEYFRAMES] + list(range(windows[-1][-1] + 1, windows[-1][-1] + 1 + STEP)))
    assert {w[-1] - w[1] for w in windows[1:]} == {GAP}, "41 = a window's last frame less its second keyframe"
    W, H = 960, 312
    X0, CW, RH, GAPY = 120, 25, 24, 12
    KS = [1, 2, 13, 41, 42, 53]
    TRACK = 12
    o = K.text(480, 18, f"the streaming cache: what frame k attends to, by table row (window of {FRAMES}, gap {GAP})", "ttl")
    for r in range(FRAMES):
        o += K.text(X0 + r * CW + CW / 2, 40, str(r), "xs")
    o += K.text(X0 - 12, 40, "table row", "xs", "end")
    for i, k in enumerate(KS):
        y = 52 + i * (RH + GAPY)
        o += K.text(X0 - 12, y + RH / 2, f"frame {k}", "sm", "end")
        seq = seqs[k]
        for r, f in enumerate(seq):
            x = X0 + r * CW + 1
            cls = "on2" if r == len(seq) - 1 else "on" if r == 0 else "on3" if r == 1 else "cell"
            o += K.rect(x, y, CW - 2, RH, "cell", 2)
            if f == 0 and 0 < r < len(seq) - 1:
                cls = "off"
            o += K.rect(x, y, CW - 2, RH, cls, 2)
            o += K.text(x + (CW - 2) / 2, y + RH / 2, str(f), "xs")
            if f == TRACK and r < len(seq) - 1:
                o += _outline(x - 1, y - 1, CW, RH + 2, hi=True)
    y = 52 + len(KS) * (RH + GAPY) + 6
    o += K.text(480, y, "orange: the first frame, row 0 · purple: the far frame, row 1 · grey: copies of the first frame's "
                "cache, the list's start · blue: the frame itself", "sm")
    o += K.text(480, y + 20, f"outlined: frame {TRACK}, a row earlier each frame, then out of reach, then the far frame at row "
                "1: its keys and values move with its row", "sm")
    return K.svg(W, H, o, "The streaming frame cache")


def yolo_tasks():
    W, H = 960, 330
    cy = 112
    o = ""
    # The image, the backbone and its taps.
    o += K.rect(14, cy - 30, 60, 60, "cell", 2)
    for i in (1, 2):
        o += f'<path d="M{14 + 20 * i},{cy - 30} L{14 + 20 * i},{cy + 30} M14,{cy - 30 + 20 * i} L74,{cy - 30 + 20 * i}" class="line"/>'
    o += K.text(44, cy + 44, "image", "sm")
    o += K.arrow([(78, cy), (94, cy)])
    o += _box(96, cy - 40, 128, 80, "backbone", "conv", "stem · 4 stages · SPPF")
    o += K.text(160, cy + 26, "C2PSA from YOLO11", "xs")
    o += K.arrow([(224, cy), (246, cy)])
    o += K.text(235, cy - 12, "taps", "xs")
    # The neck: the top-down pass, then the bottom-up pass, each returning three levels.
    levels = lambda x, cls: _pyramid(x, cy, [40, 28, 18], cls, ["8", "16", "32"])
    o += levels(270, "b conv")
    o += K.arrow([(300, cy), (316, cy)])
    o += _box(318, cy - 34, 104, 68, "top-down pass", "mix", "nearest ×2 · cat")
    o += K.arrow([(422, cy), (438, cy)])
    o += levels(462, "b mix")
    o += K.arrow([(492, cy), (508, cy)])
    o += _box(510, cy - 34, 104, 68, "bottom-up pass", "mix", "3×3 stride 2 · cat")
    o += K.arrow([(614, cy), (630, cy)])
    o += levels(654, "b mix")
    o += K.text(462, cy - 66, "levels, by stride", "xs")
    o += K.text(462, 18, "one body: the classifier's conv net, headless, and a PAN neck", "sm")
    # The heads, one column, and their named sets.
    HX, HW, SX, SW, RH = 700, 120, 834, 118, 50
    o += K.text(HX + HW / 2, 18, "heads", "sm") + K.text(SX + SW / 2, 18, "named sets", "sm")
    tasks = [
        (30, ("detection", "box, class towers"), ("boxes · classes", "strides 8, 16, 32", "YOLOv8, 11 and 26")),
        (92, ("instance masks", "+ prototype head"), ("+ mask_coefficients", "+ prototypes: stride 4", "YOLO26 -seg")),
        (154, ("depth", "fused head"), ("depth", "stride 4", "YOLO26 -depth")),
        (218, ("semantic", "class map head"), ("classes", "stride 8", "YOLO26 -sem")),
    ]
    for y, (label, sub), (names, strides, builds) in tasks:
        o += _box(HX, y, HW, RH, label, "pool", sub)
        o += K.arrow([(HX + HW, y + RH / 2), (SX - 2, y + RH / 2)])
        o += K.rect(SX, y, SW, RH, "b io", 4)
        o += K.text(SX + SW / 2, y + 12, names, "xs") + K.text(SX + SW / 2, y + 25, strides, "xs")
        o += K.text(SX + SW / 2, y + 39, builds, "xs")
        if y < 200:
            o += K.arrow([(684, cy), (HX - 2, y + RH / 2)])
    # The semantic segmenter: the top-down pass's levels, with no bottom-up pass; its head reads the finest.
    sy = 218 + RH / 2
    o += _wire([(462, cy + 53), (462, sy)])
    o += K.arrow([(462, sy), (HX - 2, sy)])
    o += K.text(581, sy - 10, "the top-down pass's levels: the head reads the finest", "xs")
    o += K.text(480, H - 34, "the tasks share the backbone and the neck, and differ in their heads; the semantic segmenter "
                "has no bottom-up pass", "sm")
    o += K.text(480, H - 14, "YOLO26's detection towers come twice, one copy for suppression and one for top-k; its "
                "segmenter's mask coefficients too", "sm")
    return K.svg(W, H, o, "One body, four tasks")


def depth_anything_policy():
    W, H = 960, 366
    ROWS = [84, 148, 212, 276]  # coarsest (stride 28) at the top
    SIDES = [14, 20, 28, 38]
    STRIDES = ["28", "14", "7", "7/2"]
    FACTORS = ["×½", "×1", "×2", "×4"]
    cy = (ROWS[0] + ROWS[3]) / 2
    ENC, RS, LVL, FA, RF, RFW, CX, HX, HW, TX, TW = 96, 224, 340, 384, 470, 160, 500, 652, 126, 808, 144
    o = ""
    # The three choices, over the parts they pick.
    for x, title, sub in [(200, "size", "small · base · large: the encoder, its taps, the widths"),
                          (CX - 30, "temporal", "four frame attentions (FA), clips of 32"),
                          (TX + TW / 2, "output", "the head's last steps")]:
        o += K.text(x, 18, title, "ttl") + K.text(x, 34, sub, "xs")
    # The image and the encoder.
    o += K.rect(14, cy - 28, 56, 56, "cell", 2)
    for i in (1, 2):
        o += (f'<path d="M{14 + 19 * i},{cy - 28} L{14 + 19 * i},{cy + 28} M14,{cy - 28 + 19 * i} '
              f'L70,{cy - 28 + 19 * i}" class="line"/>')
    o += K.text(42, cy + 42, "image", "sm")
    o += K.arrow([(74, cy), (ENC - 2, cy)])
    o += _box(ENC, ROWS[0] - 16, 104, ROWS[3] - ROWS[0] + 32, "DINOv2 ViT", "attn", "patch 14, 518 px")
    o += K.text(ENC + 117, cy, "taps", "xs")
    o += K.text(RS + 42, 60, "reassemble", "xs") + K.text(LVL, 60, "levels", "xs")
    # The refine, drawn first so the laterals run into it.
    o += K.rect(RF, ROWS[0] - 24, RFW, ROWS[3] - ROWS[0] + 48, "b mix", 6)
    o += K.text(RF + 104, ROWS[1] - 6, "DPT's refine", "ttl")
    o += K.text(RF + 104, ROWS[1] + 12, "top-down: resize,", "xs") + K.text(RF + 104, ROWS[1] + 25, "add, fuse", "xs")
    o += K.text(RF + 104, ROWS[2] + 16, "the carried level", "xs") + K.text(RF + 104, ROWS[2] + 29, "highlighted", "xs")
    for i, y in enumerate(ROWS):
        # A tap, normed, its class token dropped; projected, resampled to its level.
        o += K.arrow([(ENC + 104, y), (RS - 2, y)])
        o += K.box(RS, y - 13, 84, 26, "1×1 · " + FACTORS[i], "conv")
        o += K.arrow([(RS + 84, y), (LVL - SIDES[i] / 2 - 4, y)])
        o += _level(LVL, y, SIDES[i], STRIDES[i], "b mix")
        # The lateral into the refine: the two coarsest open with a frame-attention site.
        if i < 2:
            o += K.arrow([(LVL + SIDES[i] / 2 + 4, y), (FA - 2, y)])
            o += K.rect(FA, y - 11, 44, 22, "b slot", 5) + K.text(FA + 22, y, "FA", "xs")
            start = FA + 44
        else:
            start = LVL + SIDES[i] / 2 + 4
        o += K.arrow([(start, y), (CX - 12 if i else CX - 6, y)])
    # One top-down pass along the carried level, a frame-attention site in its two coarsest carries.
    o += _dot(CX, ROWS[0])
    for i in (1, 2, 3):
        top, y = ROWS[i - 1], ROWS[i]
        if i < 3:
            mid = (top + y) / 2
            o += K.arrow([(CX, top + (4 if i == 1 else 9)), (CX, mid - 10)], hi=True, head=False)
            o += K.rect(CX - 20, mid - 10, 40, 20, "b slot", 5) + K.text(CX, mid, "FA", "xs")
            o += K.arrow([(CX, mid + 10), (CX, y - 12)], hi=True)
        else:
            o += K.arrow([(CX, top + 9), (CX, y - 12)], hi=True)
        o += K.add(CX, y, 9)
    # The head reads the finest fused level and ends at the input's size.
    o += K.arrow([(CX + 9, ROWS[3]), (HX - 2, ROWS[3])])
    o += _box(HX, ROWS[3] - 26, HW, 52, "map head", "pool", "×2 · resize to input")
    # The three tails.
    tails = [("ReLU", "relative inverse depth", "V2 · Video Depth Anything"),
             ("σ × 20 m or 80 m", "metres, bounded", "V2 metric: indoor · outdoor"),
             ("ReLU", "metres, unbounded", "Metric Video Depth Anything")]
    for j, (label, kind, releases) in enumerate(tails):
        y = 76 + j * 80
        o += K.arrow([(HX + HW, ROWS[3]), (TX - 2, y + 25)])
        o += K.rect(TX, y, TW, 50, "b act", 4)
        o += K.text(TX + TW / 2, y + 12, label) + K.text(TX + TW / 2, y + 27, kind, "xs")
        o += K.text(TX + TW / 2, y + 40, releases, "xs")
    o += K.text(480, H - 34, "four taps, each through the encoder's final norm, reassembled to levels at strides 7/2 to 28; "
                "the head resizes the finest to the input: stride 1", "sm")
    o += K.text(480, H - 14, "FA: a frame attention, in a temporal model alone; the dashed sites are empty in Depth "
                "Anything V2, and the rest of the model is the same", "sm")
    return K.svg(W, H, o, "One model, three choices")
