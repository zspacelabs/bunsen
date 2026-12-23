"""Build The Bunsen Modelopedia: one book over bunsen's image, language and speech models.

The two halves keep their own figure, circuit and table code as packages (img: conv nets and vision transformers;
lng: language and speech models); dense prediction (part V) is written as fragments, its figures in dense/. This
script owns the page list, the bibliography (references.toml), the unified tree and overview, and each page's
placeholders. Fragments live in pages/<slug>.html; assets/ holds the stylesheet
and script.

A page takes in an architecture fragment (crates/public/bunsen/doc/architecture/<concept>/<section>.md) by
{{frag:<concept>/<section>}}, from its HTML, which `source-checks doc-links --render SNIPPETS` writes to
SNIPPETS/<concept>/<section>.html. A fragment's figure, {{fig:<name>}} in its HTML, is the committed file
fig/<name>.svg in the same tree, inlined (figures.py writes and checks those files).

Every concept's page ends with an "In bunsen" box: the concept's items in the registry (concepts.toml), each a link to
its page in the API docs, from SNIPPETS/items.json, which the same `doc-links --render` writes.

Run:  python3 build.py [OUT] --snippets SNIPPETS   (default OUT: ../src/modelopedia, where mdBook publishes it as
static files)

The mdBook preprocessor (preprocess.py) renders the fragments and runs this on every `mdbook build`. Files are written
only when their content changes, so `mdbook serve`, which watches src/, settles after one rebuild.
"""
import argparse
import html
import json
import re
import shutil
import sys
import tomllib
from pathlib import Path

sys.dont_write_bytecode = True  # keep __pycache__ out of the source tree

import figures as F
from dense import figs as DF
from img import build as IB
from img import circuits as IC
from img import figs as IF
from img import figs_tx as IFT
from lng import build as LB
from lng import figs as LF
from lng import figs_sp as LFS
from lng import svgkit as K

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "src" / "modelopedia"
BOOK = "The Bunsen Modelopedia"
TAG = "bunsen's image, language and speech models, as one modular algebra"

# ------------------------------------------------------------------ pages
IMETA = {s: (t, k, l) for _, ps in IB.PARTS for s, t, k, l in ps}
LMETA = {s: (t, k, l) for _, ps in LB.PARTS for s, t, k, l in ps}


def img(slug, title=None, lede=None):
    t, k, l = IMETA[slug]
    return (slug, title or t, k, lede or l, "img")


def lng(old, new=None, title=None, lede=None):
    t, k, l = LMETA[old]
    return (new or old, title or t, k, lede or l, "lng")


def part_pages(meta, prefix, exclude=(), mk=None):
    return [mk(s) for s in meta if s.startswith(prefix) and s not in exclude]


PARTS = [
    ("Orientation", [
        ("index", BOOK, "Overview", "bunsen's image, language and speech models, from ResNet to ZONOS3, read as one modular algebra.", "atlas"),
        ("names", "Reading the Names", "Orientation",
         "Model and checkpoint names are compressed policy: how to decode them into socket choices.", "atlas"),
    ]),
    ("I · Conv nets", [img("algebra", "The Conv-Net Algebra", "One conv-net shape, a handful of slots, and the combinators that fill them.")]
     + [img(s) for s in IMETA if s.startswith("c-")]),
    ("I · Conv families", [img(s) for s in IMETA if s.startswith("f-") and IMETA[s][1] == "Family"
                            and s in ("f-resnet", "f-resnext", "f-resnetv2", "f-res2net", "f-sknet", "f-resnest", "f-regnet")]),
    ("II · Vision transformers", [img("tx-algebra")] + [img(s) for s in IMETA if s.startswith("t-")]),
    ("II · Vision families", [img(s) for s in ("f-vit", "f-deit", "f-clip", "f-dino", "f-beit", "f-cait", "f-xcit", "f-swin")]),
    ("III · Language models", [lng("algebra", "lm-algebra")] + [lng(s, "l-" + s[2:]) for s in LMETA if s.startswith("c-")]),
    ("III · Language families", [lng(s) for s in ("f-llama", "f-mllama", "f-nanochat", "f-qwen3", "f-gemma", "f-qwen35", "f-olmicro",
                                              "f-olmoe", "f-modernbert", "f-laya")]),
    ("IV · Speech", [lng("sp-algebra")] + [lng(s) for s in LMETA if s.startswith("s-")]),
    ("IV · Speech families", [lng(s) for s in ("f-whisper", "f-qwen3asr", "f-voxtral", "f-parakeet", "f-qwen3tts", "f-zonos3", "f-voxcpm")]),
    ("V · Dense prediction", [
        ("dense-algebra", "The Dense-Prediction Algebra", "Orientation",
         "An image to maps: a backbone's taps, a pyramid fusion and heads, returning named sets of raw maps.", "dense"),
        ("d-maps", "The Map Algebra", "Combinator",
         "Steps over a feature map, in sequences: residuals, cross-stage aggregations, drops and regression tails.", "dense"),
        ("d-pyramid", "Pyramid Fusion", "Combinator",
         "Levels mixed along passes: laterals, top-down and bottom-up walks, merges and resamples; FPN, PAN, YOLO and DPT.",
         "dense"),
        ("d-heads", "Dense Heads", "Combinator",
         "Towers, map heads and fused heads; boxes from grid points and distributions; suppression, and one-to-one heads "
         "without it.", "dense"),
        ("d-masks", "Mask Prototypes", "Combinator",
         "Instance masks as combinations: prototypes per image, coefficients per detection, a sigmoid and a cut to the box.",
         "dense"),
        ("d-classmaps", "Class Maps", "Combinator",
         "Per-pixel classification: class logits at a stride, resized to the source, then the argmax at every pixel.",
         "dense"),
        ("d-depth", "Depth Outputs", "Combinator",
         "Relative inverse depth and metric depth; scale and shift by least squares; exp, sigmoid and ReLU tails; a clip "
         "in windows.", "dense"),
        ("d-frames", "Frame Attention", "Combinator",
         "Self-attention across a clip's frames at every position; clips and windows; re-fed keyframes; a streaming "
         "cache of normed inputs.", "dense"),
    ]),
    ("V · Dense families", [
        ("f-yolo", "YOLO", "Family",
         "One-stage detectors as one policy: v8, 11 and 26 by generation and scale; detection, masks, class maps and "
         "depth over one body.", "dense"),
        ("f-depth-anything", "Depth Anything", "Family",
         "DPT on DINOv2, as one policy of size, output and frames: V1's pseudo-labels, V2's synthetic teacher and metric "
         "heads, Video Depth Anything.", "dense"),
    ]),
    ("Back matter", [("references", "References", "Back matter", "The papers behind every family and combinator.", "atlas")]),
]
FLAT = [p for _, ps in PARTS for p in ps]

# ------------------------------------------------------------------ bibliography: references.toml, one key per URL
def load_refs(path=HERE / "references.toml"):
    """Reads the bibliography as key -> (authors, year, title, venue, url), refusing a URL under two keys."""
    with open(path, "rb") as f:
        table = tomllib.load(f)
    refs, by_url = {}, {}
    for k, e in table.items():
        refs[k] = (e["authors"], e["year"], e["title"], e["venue"], e["url"])
        if e["url"] in by_url:
            raise ValueError(f"references.toml: {k} and {by_url[e['url']]} share {e['url']}")
        by_url[e["url"]] = k
    return refs


REFS = load_refs()


def load_concepts(path=HERE / "concepts.toml"):
    """Reads the concept registry as page slug -> the concept's items (bunsen paths), most central first."""
    with open(path, "rb") as f:
        return {c["page"]: c["items"] for c in tomllib.load(f).values()}


CONCEPTS = load_concepts()
ITEMS_JSON = "items.json"

# ------------------------------------------------------------------ link rewriting for the language half
def lng_links(s):
    def fix(m):
        h = m.group(1)
        f, _, a = h.partition("#")
        if f == "algebra.html":
            f = "lm-algebra.html"
        elif re.fullmatch(r"c-[a-z0-9]+\.html", f):
            f = "l-" + f[2:]
        elif f == "names.html":
            a = {"examples": "lm-examples"}.get(a, "lm-grammar")
        elif f == "index.html":
            a = {"matrix": "lm-matrix", "spmatrix": "sp-matrix"}.get(a, a)
        return f'href="{f}{"#" + a if a else ""}"'
    return re.sub(r'href="([a-z0-9-]+\.html(?:#[^"]*)?)"', fix, s)


def img_links(s):
    s = s.replace('href="index.html#matrix"', 'href="index.html#conv-matrix"')
    s = s.replace('href="index.html#txmatrix"', 'href="index.html#tx-matrix"')
    return s.replace('href="names.html#examples"', 'href="names.html#img-examples"')


# ------------------------------------------------------------------ the unified tree and the map
DENSE_TREE = IB.N("Dense predictors", "", "every model below is one generic dense model: a backbone's taps, a pyramid fusion, "
                  "heads", "dense-algebra.html", [], [
    IB.N("YOLO", "2016", "one network, one pass: a box and class scores at every cell of a grid", "f-yolo.html#lineage", [], [
        IB.N("YOLOv8", "2023", "C2f aggregations; anchor-free, decoupled towers; box sides as distributions",
             "f-yolo.html#v8", [], [
            IB.N("YOLO11", "2024", "C3k2 and C2PSA aggregations; depthwise class towers", "f-yolo.html#v11", [], [
                IB.N("YOLO26", "2026", "one-to-one towers beside the others, no DFL; instance, semantic and depth heads",
                     "f-yolo.html#v26"),
            ]),
        ], flags="kit"),
    ], flags="boundary"),
    IB.N("DPT", "2021", "a ViT's layers reassembled into a pyramid, refined top-down, read by one map head",
         "f-depth-anything.html#dpt", [], [
        IB.N("Depth Anything", "2024", "DPT on DINOv2; a teacher's pseudo-labels on 62M unlabelled images",
             "f-depth-anything.html#v1", [], [
            IB.N("Depth Anything V2", "2024", "the same model; a giant teacher trained on synthetic images; metric heads",
                 "f-depth-anything.html#v2", [], [
                IB.N("Video Depth Anything", "2025", "four frame attentions in the fusion; clips of 32 frames, windows, "
                     "a stream", "f-depth-anything.html#vda"),
            ], flags="kit"),
        ], flags="boundary"),
    ], flags="boundary"),
])


def tree():
    root = ('<span class="tn"><a class="nm" href="index.html#map">Residual models</a><span class="yr"></span>'
            '<span class="dl">five generic models, one residual algebra</span></span>')
    kids = (IB.tree_node(IB.CONV_TREE) + IB.tree_node(IB.TX_TREE) + lng_links(LB.tree_node(LB.TREE))
            + IB.tree_node(DENSE_TREE))
    return ('<div class="tree-tools"><button data-act="open">expand all</button><button data-act="close">collapse all</button>'
            '<input type="search" placeholder="filter: e.g. attention, codec, 2019" aria-label="filter the tree"></div>'
            f'<ul class="tree" id="lineage"><li data-s="residual models"><details open><summary>{root}</summary>'
            f'<ul>{kids}</ul></details></li></ul>')


# The five generic models: name, page, the three parts of the chain, the families on it (a line each, wide).
ATLAS = [
    ("conv net", "algebra.html", [("stem", "conv"), ("stages of units", "mix"), ("pool · head", "pool")], ["ResNet … RegNet"]),
    ("vision encoder", "tx-algebra.html", [("patches · tokens", "conv"), ("encoder blocks", "mix"), ("token pool · head", "pool")],
     ["ViT · DeiT · DINOv2", "XCiT · Swin"]),
    ("language model", "lm-algebra.html", [("token embedding", "io"), ("decoder layers", "mix"), ("norm · head", "io")],
     ["Llama · Qwen · Gemma", "Olmicro · ModernBERT"]),
    ("speech model", "sp-algebra.html", [("front end · encoder", "conv"), ("bridge · decoder", "mix"), ("search | codec", "reg")],
     ["Whisper · Parakeet", "Qwen3-TTS · ZONOS3"]),
    ("dense predictor", "dense-algebra.html", [("backbone · taps", "conv"), ("pyramid fusion", "mix"),
                                               ("heads · named maps", "pool")],
     ["YOLOv8 · YOLO11 · YOLO26", "Depth Anything"]),
]
ATLAS_LAW = "the residual unit / sublayer:  x ← x + f(norm(x))"
ATLAS_NOTE = ["pre-activation · pre-norm · layer scale · the sandwich —", "one family of placements across all five"]
ATLAS_SUM = "every family here lowers to one of these five generic models, and every one is built from the same residual sublayer"


def atlas_wide():
    """The map at a page's width: the five models side by side, the residual law beneath them all."""
    W, H = 960, 330
    o = ""
    for i, (name, href, parts, who) in enumerate(ATLAS):
        x = 20 + i * 187.5
        cx = x + 85
        o += f'<a href="{href}">' + K.text(cx, 22, name, "ttl") + "</a>"
        for j, (lab, k) in enumerate(parts):
            o += K.box(x, 40 + j * 52, 170, 38, lab, k)
            if j < 2:
                o += K.arrow([(cx, 78 + j * 52), (cx, 92 + j * 52)])
        for j, line in enumerate(who):
            o += K.text(cx, 200 + j * 13, line, "xs")
        o += f'<path d="M{cx},222 L{cx},244" class="ar dash"/>'
    o += K.rect(20, 246, 920, 44, "b norm", 8)
    o += K.text(480, 262, ATLAS_LAW, "lbl")
    o += K.text(480, 280, " ".join(ATLAS_NOTE), "xs")
    o += K.text(480, 314, ATLAS_SUM, "sm")
    return K.svg(W, H, o, "Five generic models")


def atlas_narrow():
    """The map at a phone's width: one model a row, read at about its own size."""
    W, step = 380, 92
    o = ""
    for i, (name, href, parts, who) in enumerate(ATLAS):
        y = 10 + i * step
        o += f'<a href="{href}">' + K.text(8, y + 8, name, "ttl", "start") + "</a>"
        for j, (lab, k) in enumerate(parts):
            x = 6 + j * 128
            lines = lab.split(" · ")
            o += K.rect(x, y + 20, 112, 38, f"b {k}", 6)
            for n, line in enumerate(lines):
                o += K.text(x + 56, y + 39 + (n - (len(lines) - 1) / 2) * 15, line, "lbl")
            if j < 2:
                o += K.arrow([(x + 113, y + 39), (x + 126, y + 39)])
        o += K.text(8, y + 72, " · ".join(who), "sm", "start")
    y = 10 + len(ATLAS) * step
    o += K.rect(6, y, 368, 62, "b norm", 8)
    o += K.text(190, y + 16, ATLAS_LAW, "lbl")
    for j, line in enumerate(ATLAS_NOTE):
        o += K.text(190, y + 34 + j * 13, line, "xs")
    lines = ["every family here lowers to one of these five", "generic models, and every one is built from the",
             "same residual sublayer"]
    for j, line in enumerate(lines):
        o += K.text(190, y + 82 + j * 15, line, "sm")
    return K.svg(W, y + 82 + 15 * len(lines), o, "Five generic models")


def atlas_map():
    """The overview's map, laid out twice: the stylesheet shows the narrow one on a phone, the wide one elsewhere."""
    return f'<div class="atlas-wide">{atlas_wide()}</div><div class="atlas-narrow">{atlas_narrow()}</div>'


# ------------------------------------------------------------------ cross-links between the halves
SEE_ALSO = {
    "t-attention": [("l-attention", "causal attention in language models: GQA, the output gate")],
    "t-xca": [("c-attention", "channel attention in conv nets: the diagonal case"), ("c-conv", "depthwise and grouped convs")],
    "l-attention": [("t-attention", "self-attention in vision encoders"), ("c-attention", "channel attention in conv nets")],
    "t-mlp": [("l-mlp", "feed-forwards in language models: ReLU², SwiGLU, GeGLU")],
    "l-mlp": [("t-mlp", "the MLP in vision encoders")],
    "l-moe": [("s-routes", "ZONOS3's latent mixture of experts")],
    "t-sublayer": [("l-sublayer", "the same sublayer in language models: RMSNorm, 1 + w, the sandwich"),
                   ("c-residual", "the conv residual unit it descends from")],
    "l-sublayer": [("t-sublayer", "all four norm slots, layer scale and drop path"), ("c-residual", "the conv residual unit")],
    "c-residual": [("t-sublayer", "the transformer's residual sublayer"), ("lm-algebra", "the residual stream"),
                   ("d-maps", "the residual as one step kind among many")],
    "t-window": [("l-mask", "sliding windows and layer patterns in language models")],
    "l-mask": [("t-window", "window attention in Swin")],
    "c-attention": [("t-attention", "self-attention"), ("l-attention", "causal self-attention")],
    "algebra": [("dense-algebra", "the conv net as a dense predictor's backbone"),
                ("d-maps", "the steps a conv net's stem, stages and units are made of")],
    "tx-algebra": [("lm-algebra", "the same algebra for language models"), ("sp-algebra", "and for speech"),
                   ("dense-algebra", "the vision encoder as a dense predictor's backbone")],
    "dense-algebra": [("algebra", "the conv net, one of its backbones"), ("tx-algebra", "the vision encoder, the other"),
                      ("f-yolo", "the YOLO line, the dense model on a conv net"),
                      ("f-depth-anything", "the Depth Anything line, the dense model on a vision transformer")],
    "d-maps": [("algebra", "the conv net, built of these steps"), ("c-residual", "why the add trains"),
               ("c-drop", "drop path and DropBlock"), ("d-pyramid", "the fusion whose laterals and fuses are sequences"),
               ("d-depth", "what the regression tails' depth means"),
               ("d-frames", "the step kind that mixes a clip's frames"),
               ("f-yolo", "the YOLO generations, which choose among the aggregations")],
    "d-pyramid": [("d-maps", "the steps its laterals, resamples and fuses are made of"),
                  ("tx-algebra", "the one-resolution encoder a reassemble makes a pyramid of"),
                  ("c-residual", "the residual unit DPT's conv units descend from"),
                  ("d-heads", "the heads that read the fused levels"),
                  ("d-frames", "the frame attentions Video Depth Anything puts in DPT's laterals and carry slots"),
                  ("f-depth-anything", "DPT and the Depth Anything releases built on its reassemble and refine")],
    "d-heads": [("d-pyramid", "the levels heads read, and the fusion inside a fused head"),
                ("d-maps", "the steps towers, collapses and stages are made of"),
                ("c-head", "the conv net's head: one vector, where a dense head returns maps"),
                ("d-masks", "what a segmenter's prototypes and mask coefficients make"),
                ("d-classmaps", "what a semantic segmenter's class map holds"),
                ("d-depth", "what a depth head's map holds"),
                ("f-yolo", "the towers each YOLO generation chooses")],
    "d-masks": [("d-heads", "the prototype head, the coefficient towers, and the selection before assembly"),
                ("d-classmaps", "the other way to label pixels: a class each, no instances")],
    "d-classmaps": [("d-heads", "the map head that returns the logits"),
                    ("d-pyramid", "the top-down pass, which FCN's skips anticipate"),
                    ("d-masks", "instance masks, which a class map is not"),
                    ("d-depth", "depth maps, which come back to the source the same way")],
    "d-depth": [("d-heads", "the map heads and the fused head that return depth"),
                ("d-maps", "the steps a head's tail is made of"),
                ("d-classmaps", "the three steps back to the source image"),
                ("d-frames", "the frame attentions a video model's windows and stream run"),
                ("f-depth-anything", "the Depth Anything releases: relative, bounded metric and ReLU metric")],
    "d-frames": [("d-depth", "the windows' alignment and blend, and the stream's maps"),
                 ("d-pyramid", "DPT's fusion and its carry slots, where Video Depth Anything puts them"),
                 ("d-maps", "the step kinds a frame attention is one of"),
                 ("t-attention", "self-attention over a map's patches, where this one is over frames"),
                 ("l-cache", "the KV cache, which a frame cache is not"),
                 ("f-depth-anything", "Video Depth Anything, which puts four in DPT's fusion")],
    "f-yolo": [("dense-algebra", "the dense model every YOLO task lowers to"),
               ("d-maps", "the cross-stage aggregations: C2f, C3k2, C3k, SPPF, C2PSA"),
               ("d-pyramid", "the neck: top-down, then bottom-up, concatenating"),
               ("d-heads", "the towers, distribution box regression, suppression and one-to-one heads"),
               ("d-masks", "the instance segmenter's prototypes"), ("d-classmaps", "the semantic segmenter's class map"),
               ("d-depth", "the depth estimator's metric depth"), ("algebra", "the conv net, the YOLO backbone")],
    "f-depth-anything": [("dense-algebra", "the dense model every release lowers to"),
                         ("d-pyramid", "DPT's reassemble and refine"),
                         ("d-heads", "DPT's map head, which resizes to the input"),
                         ("d-depth", "relative inverse depth, the bounded and ReLU tails, a clip in windows"),
                         ("d-frames", "the frame attentions, their windows, keyframes and stream"),
                         ("f-dino", "DINOv2, the encoder"), ("tx-algebra", "the vision encoder, the backbone"),
                         ("f-yolo", "the other dense family, on a conv net")],
    "f-dino": [("f-depth-anything", "Depth Anything, DPT on a DINOv2 encoder")],
    "lm-algebra": [("tx-algebra", "the vision encoder's version"), ("sp-algebra", "speech models built on it")],
    "s-encoder": [("t-patch", "patch embedding, vision's stem")],
    "s-stem": [("t-patch", "patch embedding, vision's stem"), ("t-merge", "patch merging")],
    "s-codec": [("t-merge", "patch merging, the downward twin of a patch-up")],
    "f-mllama": [("f-vit", "the ViT its vision encoder is"), ("t-patch", "patch embedding and position embeddings"),
                 ("s-bridge", "the four ways audio meets text")],
}


def see_also(slug):
    if slug not in SEE_ALSO:
        return ""
    title = {p[0]: p[1] for p in FLAT}
    items = " · ".join(f'<a href="{s}.html">{html.escape(title[s])}</a> ({html.escape(why)})' for s, why in SEE_ALSO[slug])
    return f'<section><div class="callout defer"><span class="t">Elsewhere in the Bunsen Modelopedia</span>{items}</div></section>'


# ------------------------------------------------------------------ the "In bunsen" box: a concept's items in the API docs
def load_item_urls(snippets):
    """Each registry item's page in the API docs, by its path: SNIPPETS/items.json, from `doc-links --render`."""
    render = "`cargo run -p source-checks -- doc-links --render SNIPPETS`"
    if snippets is None:
        raise ValueError(f"the \"In bunsen\" boxes need the registry items' URLs: build.py --snippets SNIPPETS, after {render}")
    path = Path(snippets) / ITEMS_JSON
    if not path.is_file():
        raise ValueError(f"no {path}: run {render}")
    return json.loads(path.read_text())


def in_bunsen(slug, urls):
    """The page's "In bunsen" box: its concept's registry items, most central first, each linked to its page in the API
    docs. A module shows its path below `bunsen::` (a line may break after each `::`), any other item its name; the
    title is the full path. An item with no URL (doc-links reports it) is shown unlinked."""
    if slug not in CONCEPTS:
        return ""
    links = []
    for path in CONCEPTS[slug]:
        url = urls.get(path)
        below = path.removeprefix("bunsen::")
        name = below if url is None or url.endswith("/index.html") else below.rpartition("::")[2]
        code = f'<code>{html.escape(name).replace("::", "::<wbr>")}</code>'
        links.append(f'<a href="{html.escape(url)}" title="{html.escape(path)}">{code}</a>' if url
                     else f'<span title="{html.escape(path)}">{code}</span>')
    return f'<section><div class="callout api"><span class="t">In bunsen</span>{" · ".join(links)}</div></section>'


# ------------------------------------------------------------------ placeholders, per half
def img_circuit(m):
    key, _, note = m.group(1).partition("|")
    spec, parent = IC.C[key]
    ch = IC.changed(key)
    tx = spec.get("board") == "tx"
    extra = {"layers": "Layer choices", "order": "Socket order", "tap": "Shortcut tap"}

    def cname(c):
        if c in extra:
            return extra[c]
        if tx:
            n = IFT.TX_CAPTION[c]
            return n[0].upper() + n[1:] if not n.isupper() else n.title()
        return IF.SLOT_NAME[c].title()
    names = [cname(c) for c in IC.SLOTS if c in ch]
    cap = f"<b>{html.escape(spec['name'])}.</b> "
    if parent:
        cap += f"Δ vs {html.escape(IC.C[parent][0]['name'])}: {', '.join(names) or 'none'}. "
    cap += note.strip()
    board = IFT.circuit_tx(spec, ch) if tx else IF.circuit(spec, ch)
    return f'<figure class="fig circuit" id="circuit-{key}">{board}<figcaption>{cap}</figcaption></figure>'


def render_img(body):
    body = re.sub(r"\{\{circuit:([a-z0-9-]+(?:\|[^}]*)?)\}\}", img_circuit, body)
    body = re.sub(r"\{\{fig:([a-z0-9_]+)\}\}", lambda m: getattr(IFT if hasattr(IFT, m.group(1)) else IF, m.group(1))(), body)
    body = re.sub(r"\{\{regnet:([0-9.,]+)\}\}",
                  lambda m: IF.regnet_widths(tuple(t(v) for t, v in zip((int, int, float, float), m.group(1).split(","))))[0],
                  body)
    return img_links(body)


def render_lng(body):
    body = re.sub(r"\{\{circuit:([a-z0-9-]+(?:\|[^}]*)?)\}\}", LB.circuit, body)
    body = re.sub(r"\{\{fig:([a-z0-9_]+)\}\}", lambda m: getattr(LFS if hasattr(LFS, m.group(1)) else LF, m.group(1))(), body)
    body = body.replace("{{matrix:sp}}", LB.matrix("sp"))
    return lng_links(body)


def render_dense(body):
    """Part V's page: the figures between its sections, {{fig:<name>}}, are dense/figs.py's."""
    return FIG.sub(lambda m: getattr(DF, m.group(1))(), body)


def render_atlas(body):
    body = body.replace("{{fig:atlas_map}}", atlas_map()).replace("{{tree}}", tree())
    body = body.replace("{{matrix:conv}}", IB.matrix()).replace("{{matrix:tx}}", IB.matrix("tx"))
    body = body.replace("{{matrix:lm}}", lng_links(LB.matrix())).replace("{{matrix:sp}}", lng_links(LB.matrix("sp")))
    return body.replace("{{refs}}", refs_page())


def venue(k):
    _, y, _, v, _ = REFS[k]
    return v if str(y) in v else f"{v}, {y}"


def refs_page():
    items = []
    for k, (a, y, t, v, u) in sorted(REFS.items(), key=lambda kv: (kv[1][1], kv[1][0], kv[0])):
        items.append(f'<li id="{k}"><b>{html.escape(t)}</b>. {html.escape(a.rstrip("."))}. <i>{html.escape(venue(k))}</i>. '
                     f'<a href="{u}">{html.escape(u)}</a></li>')
    return f'<ol class="refs">{"".join(items)}</ol>'


# ------------------------------------------------------------------ shell
def nav(here):
    """The side contents: each part's pages, under its name; a part with no page yet is left out."""
    out = []
    for part, pages in PARTS:
        if not pages:
            continue
        items = "".join(f'<li><a href="{p[0]}.html"{" class=here" if p[0] == here else ""}>'
                        f'{"Overview" if p[0] == "index" else p[1]}</a></li>' for p in pages)
        out.append(f"<h4>{part}</h4><ol>{items}</ol>")
    return "".join(out)


def mobile_nav():
    items = "".join(f'<li><a href="{p[0]}.html">{"Overview" if p[0] == "index" else p[1]}</a></li>' for p in FLAT)
    return f'<details class="mobile-nav"><summary>{BOOK} — contents</summary><ol>{items}</ol></details>'


SHELL = LB.SHELL.replace("rs-theme", "mp-theme").replace(
    '<div class="tag">Language and speech models, as modular algebra</div>',
    f'<div class="tag">{TAG}</div><div class="tag"><a href="../index.html">← The Bunsen Book</a></div>')


FRAG = re.compile(r"\{\{frag:([a-z0-9_]+/[a-z0-9_-]+)\}\}")
FIG = re.compile(r"\{\{fig:([a-z0-9_]+)\}\}")


def render_frags(slug, body, snippets):
    """Fills each {{frag:<concept>/<section>}} with the fragment's HTML, from the snippets directory, and the
    fragment's {{fig:<name>}} with its figure's file, inlined.

    The snippets' links name final page slugs, so this runs after a half's link rewriting."""
    def frag(m):
        if snippets is None:
            raise ValueError(f"{slug}: {m.group(0)} needs the fragments' HTML: build.py --snippets SNIPPETS, after "
                             "`cargo run -p source-checks -- doc-links --render SNIPPETS`")
        path = Path(snippets) / f"{m.group(1)}.html"
        if not path.is_file():
            raise ValueError(f"{slug}: {m.group(0)}: no {path}")
        try:
            return FIG.sub(lambda f: F.inline_file(f.group(1)), path.read_text())
        except ValueError as e:
            raise ValueError(f"{slug}: {m.group(0)}: {e}") from None
    return FRAG.sub(frag, body)


def render_page(i, slug, title, kicker, lede, src, snippets, urls):
    body = (HERE / "pages" / f"{slug}.html").read_text()
    body = {"img": render_img, "lng": render_lng, "dense": render_dense, "atlas": render_atlas}[src](body)
    body = render_frags(slug, body, snippets)
    body += in_bunsen(slug, urls)
    body += see_also(slug)
    cited = []

    def cite(m):
        links = []
        for k in [k.strip() for k in m.group(1).split(",")]:
            if k not in REFS:
                raise KeyError(f"{slug}: unknown citation {k}")
            if k not in cited:
                cited.append(k)
            n = cited.index(k) + 1
            links.append(f'<a href="#ref-{n}" title="{html.escape(REFS[k][2])} ({REFS[k][1]})">{n}</a>')
        return f'<sup class="cite">[{",".join(links)}]</sup>'
    body = re.sub(r"\{\{cite:([a-z0-9_, ]+)\}\}", cite, body)
    pagerefs = ""
    if cited:
        lis = "".join(
            f'<li id="ref-{n+1}">{html.escape(REFS[k][0].rstrip("."))}. <a href="references.html#{k}">{html.escape(REFS[k][2])}</a>. '
            f'{html.escape(venue(k))}. <a href="{REFS[k][4]}">↗</a></li>' for n, k in enumerate(cited))
        pagerefs = f'<section><h2>Cited on this page</h2><ol class="refs-page">{lis}</ol></section>'
    prev = FLAT[i - 1] if i > 0 else None
    nxt = FLAT[i + 1] if i + 1 < len(FLAT) else None
    pager = '<div class="pager">'
    pager += f'<a href="{prev[0]}.html"><span class="d">← previous</span>{prev[1]}</a>' if prev else "<span></span>"
    pager += f'<a href="{nxt[0]}.html" style="text-align:right"><span class="d">next →</span>{nxt[1]}</a>' if nxt else ""
    pager += "</div>"
    page_title = title if slug == "index" else f"{title} · {BOOK}"
    out = SHELL.format(title=html.escape(page_title), lede=html.escape(lede), mobile=mobile_nav(), nav=nav(slug), book=BOOK,
                       kicker=kicker, h1=html.escape(title), body=body, pagerefs=pagerefs, pager=pager)
    left = re.findall(r"\{\{[^}]*\}\}", out)
    if left:
        raise ValueError(f"{slug}: unresolved {left}")
    return out


def build(out=OUT, snippets=None):
    """Renders every page into `out`, copies the assets, and removes files no page or asset produces. `snippets` is
    the directory `doc-links --render` writes: the fragments' HTML, which a page's {{frag:..}} needs, and the registry
    items' URLs, which every concept's "In bunsen" box needs.

    Returns the number of files written (unchanged files are left alone)."""
    out = Path(out)
    urls = load_item_urls(snippets)
    out.mkdir(parents=True, exist_ok=True)
    files = {f"{p[0]}.html": render_page(i, *p, snippets=snippets, urls=urls).encode() for i, p in enumerate(FLAT)}
    for a in sorted((HERE / "assets").glob("*.[cj]s*")):
        files[a.name] = a.read_bytes()
    written = 0
    for name, data in files.items():
        path = out / name
        if not path.exists() or path.read_bytes() != data:
            path.write_bytes(data)
            written += 1
    for path in out.iterdir():
        if path.name not in files:
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Build {BOOK}.")
    parser.add_argument("out", nargs="?", type=Path, default=OUT, help=f"the output directory (default: {OUT})")
    parser.add_argument("--snippets", type=Path, required=True,
                        help="the fragments' HTML and the items' URLs, from `source-checks doc-links --render`")
    args = parser.parse_args()
    n = build(args.out, args.snippets)
    print(f"{len(FLAT)} pages in {args.out} ({n} files written)")
