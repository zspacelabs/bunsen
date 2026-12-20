### The residual

A residual step adds a path's output back to its input:

y = act(shortcut(p) + droppath(γ ⊙ path(p))),  p = pre(x)

The path is a sequence. `pre` is an optional norm and activation of the input,
read by the path and the shortcut; `γ` an optional per-channel **layer scale**,
introduced with [CaiT][ref:touvron2021cait]; `droppath` stochastic depth, in
training only; `act` an optional activation after the add. The shortcut is one
of four:

- the **identity**: `p`;
- the **raw identity**: `x`, before `pre`, which leaves the stream itself
  un-normalized;
- a **projection**: a sequence of its own from `p` to the path's channels at
  the path's stride;
- **none**: the step is its path alone, and no drop path applies, since a
  dropped path would leave nothing.

Every unit of part I is one. The basic and bottleneck units of
[ResNet][ref:he2016] are a path of conv steps, the identity or a projection,
and an activation after the add; a pre-activation unit has a `pre`, its
identity the raw one; a [ConvNeXt][ref:liu2022convnext] block is a depthwise
conv, a norm and two `1x1` convs, a layer scale and the identity, with nothing
after the add. The YOLO line's units are residuals too: a residual pair is two
`3x3` conv blocks and the identity, with nothing after the add. With no
shortcut, a residual is a sequence wrapped as one step, and an aggregation that
keeps every step's output keeps only its end: YOLOv8's neck wraps its plain
conv pairs so. [The Residual Unit][mp:residual_unit] covers why the add
trains, and [Shortcuts][mp:shortcut] the projections.
