### Per-pixel classification

[FCN][ref:long2015fcn] made a classifier dense. A classifier's fully connected
layers are convs whose kernels cover their whole input; run as convs over a
larger feature map, they give class scores at every position, for an input of
any size, trained by a softmax over the classes and a cross-entropy at every
pixel. The map is coarse, at the backbone's stride, 32 in FCN's first form.
FCN upsamples it by transposed convs that start as bilinear interpolation, and
adds predictions from the stride-16 and stride-8 maps, so the coarse map's
meaning meets the finer maps' detail. Those skips are an early form of the
top-down pass ([Pyramid Fusion][mp:pyramid_fusion]).

YOLO26's semantic segmenter is that shape on the YOLO body. It takes the
detector's backbone and the top-down pass alone, so its finest level, at
stride 8, has seen the coarser two. Its head is a map head on that level with
no collapse and no stages: a `3x3` conv block, then a plain `1x1` conv to one
logit per class, 19 for Cityscapes ([map heads][mp:dense_heads/maps]). The
coarsest level is the backbone's own, and no head reads it.
