### The prototype head and the coefficient towers

The prototypes are one map head's output
([map heads][mp:dense_heads/maps]). YOLO26's adds the two coarser levels into
the finest, at stride 8, refines the sum, and raises it once by a ×2
transposed conv, to stride 4: a 640-pixel input has 160 × 160 prototype
pixels. That is finer than any level a detector reads, because a mask's edge
needs it; YOLACT's prototypes sit at stride 4 too. The head's width grows with
the model's size, 64 channels for the smallest to 384 for the largest; its
output is always the 32 prototypes.

The coefficients are a tower set beside the box and class sets: on each level
two `3x3` conv blocks, then a plain `1x1` conv to 32 values per grid point. The
decoder flattens them in the box and class sets' order, so a selected point's
index reads its coefficients ([decode][mp:dense_heads/decode]). YOLO26 has two
copies, as it has of its box and class towers: the one-to-one copy goes with
the top-k selection, the other with suppression
([one-to-one heads][mp:dense_heads/one_to_one]). Both read the one prototype
map.
