### Map heads and their stages

A **map head** returns one map, built in three parts:

- the **collapse**: each coarser level refined by steps of its own, at its own
  resolution, then upsampled exactly to the finest level's resolution and added
  to it. Each level comes straight from its own map, with nothing carried from
  level to level as a pass carries it. A head may collapse only the levels next
  to the finest, or none and read the finest alone;
- **pre**: steps over the collapsed map, at its resolution;
- **stages**, in order, each a **resample** and then steps at the new
  resolution. A stage's resample is an exact upsample (a nearest one, an
  interpolation by whole factors, or a transposed conv whose kernel is its
  stride), or a **resize to the input's size**, which at most one stage has.

map = stageₙ ∘ ⋯ ∘ stage₁ ∘ pre ∘ collapse

The map's stride is the finest level's, divided by each stage's factor, and
exactly 1 after a resize to the input. The heads in bunsen:

| head | collapse | pre | stages | stride |
|---|---|---|---|---|
| YOLO26's prototypes | the two coarser levels: a `1x1` conv block, nearest ×2 and ×4 | two `3x3` conv blocks | a ×2 transposed conv, a `3x3` conv block, a `1x1` conv block | 4 |
| YOLO26's class map | none | a `3x3` conv block, a `1x1` conv | none | 8 |
| YOLO26's depth, in a fused head | none | a `3x3` conv block | a ×2 transposed conv, a `3x3` conv block, a `1x1` conv, an exponential | 4 |
| DPT's depth, Depth Anything's | none | none | bilinear ×2, a `3x3` conv; a resize to the input, a `3x3` conv, an activation, a `1x1` conv, the output's activation | 1 |

[DPT][ref:ranftl2021dpt]'s head is sized to the input. Its first stage's ×2 is
the finest fusion block's upsample, which a pass list leaves to the head
([DPT's refine][mp:pyramid_fusion/refine]), and a `3x3` conv to half the width.
Its second resizes, bilinearly with the corners aligned, to the input's size,
and ends in one channel. On a patch-14 ViT the finest level sits at stride 7/2,
and the first stage takes it to 7/4. No whole factor reaches the input from
there: a 518-pixel image has 37 patches a side, the map 296 rows after the ×2,
and 296 · 7/4 = 518. A resize reaches it at any input the backbone takes. A
head with fixed factors, as YOLO's, ends at a stride of the levels. What each
map holds is its own page's: [Mask Prototypes][mp:mask_prototypes],
[Class Maps][mp:class_maps] and [Depth Outputs][mp:depth_outputs].
