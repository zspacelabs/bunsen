### Pyramid fusion

How much of the image a level's position sees is fixed by its depth in the
backbone: a fine level is sharp but shallow, a coarse one deep but blurred. A
**pyramid fusion** lets each level borrow from the others. It runs **passes**
over the levels. A top-down pass starts at the coarsest level, which passes
through, and walks to the finest: each later level becomes
`fuse(cat(resample(carried), level))`, where `carried` is the previous level's
result, resampled to this level's resolution. A bottom-up pass walks the other
way. A merge may add instead of concatenating, and optional **laterals** refine
each level before the passes. The fusion returns as many levels as it reads,
each at its own resolution, so one fusion can follow another.

The published necks are pass lists:

| neck | laterals | passes | resample | merge |
|---|---|---|---|---|
| [FPN][ref:lin2017fpn] | a `1x1` conv | top-down | nearest ×2 | add |
| [PAN][ref:liu2018panet] | FPN's | top-down, then bottom-up | FPN's; bottom-up, a stride-2 `3x3` conv | add |
| YOLO | none | top-down, then bottom-up | nearest ×2; bottom-up, a stride-2 `3x3` conv | concatenate |
| [DPT][ref:ranftl2021dpt] | a `3x3` conv and a residual unit | top-down | a bilinear resize to the neighbour's size | add |

[Pyramid Fusion][mp:pyramid_fusion] covers the passes, merges and resamples in full.
