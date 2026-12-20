### Heads

A head reads the fused levels and returns one or more named sets of maps. It is
one of three kinds:

- **towers**: named sets of towers, each set a tower of its own on every level
  (no weights shared across levels), returning one raw map per level at the
  level's resolution. A detector's head is a box set and a class set;
- a **map head**: one map. Some or all of the coarser levels are refined,
  upsampled exactly to the finest level's resolution and added to it (with none,
  the head reads the finest level alone); steps follow, then stages, each an
  exact upsample, or a resize to the input image's size, and the steps at the
  new resolution. Mask prototypes, a class map and a depth map are each one;
- a **fused head**: a pyramid fusion of its own, then heads over its levels. A
  depth head with a feature pyramid of its own is one.

A model may have several heads: a segmenting detector has towers and a map head
for its prototypes. [Dense Heads][mp:dense_heads] covers the towers, box
regression and selection; [Mask Prototypes][mp:mask_prototypes],
[Class Maps][mp:class_maps] and [Depth Outputs][mp:depth_outputs] cover what
the map heads predict.
