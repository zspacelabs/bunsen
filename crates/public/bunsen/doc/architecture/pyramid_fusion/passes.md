### Passes

A **pass** walks the levels in one direction: **top-down** from the coarsest
to the finest, **bottom-up** from the finest to the coarsest. The level it
starts from passes through. Each later level `i` is updated by a step of its
own, from its neighbour `j`, the level the walk has just left, already
updated:

yᵢ = fuse(merge(carry(resample(yⱼ)), xᵢ))

where `xᵢ` is the level as the pass received it, and `carry` optional steps
on the resampled level (DPT's refine, below, shows their use). A pass over `n`
levels has `n − 1` steps, each with weights of its own.

The two directions do different work. Top-down carries what the deepest level
knows, which things are in view, to the fine levels, which know where they
are: the case [FPN][ref:lin2017fpn] makes for its top-down pathway, so that
a detector reads semantically strong maps at every scale. Bottom-up carries
the fine levels' precise localization upward. [PANet][ref:liu2018panet] adds
it for that reason: without it, a fine feature reaches the coarsest level only
through the backbone, more than a hundred layers deep; along the bottom-up
pass, it takes fewer than ten.

Passes compose: each reads the levels the one before it returned. After a
top-down pass and a bottom-up pass, the finest level, the first pass's last,
passes through the second; the coarsest passes through the first and is the
second's last; each level between is updated by both.

![Two passes over three levels][fig:pyramid_passes]

**Two passes over three levels: YOLO's neck.** The coarsest level is drawn at
the top, so the top-down pass runs down the page. It starts at the coarsest
level, which passes through; each finer level is concatenated with the level
above it, upsampled ×2, and the two are fused by a cross-stage aggregation.
The bottom-up pass starts at the finest level, now fused, and carries each
result to the next coarser level through a stride-2 conv. The highlighted
paths are the carried levels. FPN's pass list is the dashed laterals and the
first pass, with adds; PAN's is both passes, with adds.
