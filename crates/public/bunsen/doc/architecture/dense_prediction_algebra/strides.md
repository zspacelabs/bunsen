### Exact strides and the input multiple

A map's **stride** is the input's size over the map's, per side, and bunsen
keeps it as an exact rational. A backbone's strides are whole numbers. A
level's is its tap's stride times the reassemble's scale for it: a ×4
upsample of a stride-14 tap is at 7/2. A tower set's maps are at the levels'
strides. A map head's map is at the finest level's stride over each upsample
factor, exactly (a fraction when the factor doesn't divide it), or at stride 1
after a resize to the input's size. DPT's depth map passes through 7/4 on the
way to stride 1. A decoder that steps by whole pixels, as a box decoder's grid
of anchor points does, asks for whole strides and refuses a fraction.

The input must tile: each side a multiple of the backbone's **input multiple**,
so that every feature map is a whole fraction of it. A conv net's is its
coarsest stride (32 for YOLO); a vision encoder's is its patch size (14 for
DPT on a patch-14 ViT), and it runs at any such multiple only when its
position table resamples to the grid, else at its own image size alone. The
model card's eval transform gets the image there: a letterbox padded to
multiples of 32 for a YOLO model, a resize to multiples of 14 for Depth
Anything. A strided conv in a reassemble rounds an odd side up (37 rows to 19,
for a 518-pixel input at patch 14), so a level's stride there is nominal; a
fusion meets such a level with a resize to its neighbour's size, not a fixed
factor.
