### Cross-stage aggregation

[CSPNet][ref:wang2020cspnet] traced much of a deep conv net's cost to gradient
information duplicated across its layers, and split each stage: part of the
base layer's channels goes through the stage's blocks, the rest bypasses them,
and the two meet again at the stage's end, a **cross-stage** merge. An
aggregation is that merge, generalized:

y = fuse(cat(bypass, kept(chain(c))))

The **entry** splits the input `x` into the bypass and the chain's input `c`,
one of three ways: **halves**, one conv whose output's channel halves are the
bypass and `c`; **projections**, two convs of `x`, one for each; or **whole**,
one conv, all of it `c`, with no bypass. The **chain** is a sequence that keeps
its input's size. The aggregation **keeps** either all of the chain's maps,
`c` and every step's output, or the last alone, and concatenates them with the
bypass, bypass first or last. A conv block, the **fuse**, mixes the
concatenation to the output's channels. The channels add up: halves of `2h`
and a chain of `n` steps on `h` that keeps all concatenate `(2 + n)·h`. The
entry and the fuse may stride; the chain may not.

![Three aggregations][fig:map_aggregate]

**Three aggregations.** The dots are the maps each keeps, and the order they
meet the concatenation in, top to bottom, is its order. Halves keep the chain's
input and every step's output, after the bypass; projections keep only the
chain's end, before the bypass; a whole entry has no bypass, and the taps of
its chain of pools see ever larger windows.

The YOLO line's blocks are all aggregations:

| block | entry | chain | keeps | order |
|---|---|---|---|---|
| C2f (YOLOv8), C3k2 (YOLO11, YOLO26) | halves | residual or plain pairs, C3k blocks, or a pair then an attention layer | all | bypass first |
| C3k, inside C3k2 | projections | two residual pairs | last | chain first |
| SPPF | whole | three 5×5 max pools at stride 1 | all | no bypass |
| C2PSA (YOLO11, YOLO26) | halves | attention layers | last | bypass first |

Three chained 5×5 max pools see windows of 5, 9 and 13, so SPPF's taps are
those of parallel 5×5, 9×9 and 13×13 pools, computed with small windows.
YOLO26's SPPF has no activation on its entry and adds its input back: an
aggregation inside a residual.
