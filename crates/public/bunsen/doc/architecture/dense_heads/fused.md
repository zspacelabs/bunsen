### The fused head

A **fused head** is a pyramid fusion of its own, then heads over the levels it
returns, their sets in turn. A fusion returns as many levels as it reads, at
the same strides, so the heads inside read what any head reads, and a fused
head can hold another.

It lets one task fuse again without changing the body the tasks share. YOLO's
detector, instance segmenter and depth estimator are built on one body, the same
backbone and neck. The depth estimator's head then builds a feature pyramid
network of its own over the neck's three levels, at its own width `c`: a `1x1`
conv block on each level to `c`, then one top-down pass that upsamples by
bilinear ×2, adds, and fuses each sum with two `3x3` conv blocks. A map head
reads the finest result alone: a `3x3` conv block to `c / 2`, a ×2 transposed
conv to stride 4, a `3x3` conv block to `c / 4`, and a `1x1` conv to one
channel, the log-depth ([Depth Outputs][mp:depth_outputs/exp]).

A map head's collapse and a fusion's pass both bring the coarser levels into
the finest, in different ways. A collapse adds each coarser level once, from
its own map, with nothing between the adds. A pass carries each sum on to
the next level and refines it there, so the finest level sees the coarsest
through every level between. YOLO26's prototypes are a collapse; its depth is
a pass, then a map head.
