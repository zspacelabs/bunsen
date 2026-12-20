### Towers and decoupled heads

A **tower** is a sequence of steps that keeps its level's resolution and ends
in the map a set predicts. A **tower set** names what it predicts (`boxes`,
`classes`) and has one tower per level, so it returns one raw map per level, at
the level's stride. No weights are shared across levels: each level's tower
learns the objects of its own scale. [FCOS][ref:tian2019fcos] shares one tower
across its levels instead; YOLO gives every level towers of its own.

A head is **decoupled** when the box and the class have towers of their own
from the level on, not one shared trunk with two final convs. The two tasks
pull a shared trunk apart: a class score should hold steady across an object,
and a box side should change sharply at its edge. A detector's head is then two
tower sets, and every further thing it predicts per point is one more:

| set | tower, on each level | channels out |
|---|---|---|
| `boxes` | two `3x3` conv blocks to b, then a `1x1` conv | 4 · bins: 64 for YOLOv8 and YOLO11 (16 bins), 4 for YOLO26 (1) |
| `classes` | YOLOv8: two `3x3` conv blocks to k; YOLO11, YOLO26: depthwise, below; then a `1x1` conv | one logit per class |
| `mask_coefficients` | two `3x3` conv blocks to max(c₁ / 4, m), then a `1x1` conv | m: 32 for YOLO26 |

Each conv block is a conv, a batch norm and an activation; each tower's last
`1x1` conv is plain, with a bias and nothing after it, since it emits raw
values. The widths are set by the finest level's width `c₁` and hold on every
level: b = max(16, c₁ / 4, 4 · bins) and k = max(c₁, min(classes, 100)). From
YOLO11 on, a class tower is two pairs of a depthwise `3x3` conv block and a
`1x1` conv block, a cheaper tower for the wider set. The mask coefficients
meet a map head's prototypes ([Mask Prototypes][mp:mask_prototypes]), and
YOLO26 has two copies of each set
([one-to-one heads][mp:dense_heads/one_to_one]).
