### The macro shape

![The dense model][fig:dense_macro]

**One model, four parts.** The backbone's feature maps are tapped, made a
pyramid when they aren't one, fused, and read by heads, whose named sets keep
their maps' strides. The strides are examples: `s` is 8 for a YOLO model,
whose prototypes sit at `s / 2`; a DPT model's levels start at a quarter of its
patch, and its depth map is at stride 1.

Every part after the taps works on a **pyramid**: a list of maps, finest
first, each a **level**, with a channel count and a stride of its own. The
reassemble turns maps into levels one for one, the fusion returns as many
levels as it reads, each at its own resolution, and every head is given all of
them. Inside, every projection, lateral, fuse, tower and refine is a sequence
of map steps (a conv block, a residual unit, a cross-stage aggregation, a frame
attention), the steps a conv net's stages are made of.
[The Map Algebra][mp:map_algebra] covers them.
