### Reassemble

A vision encoder keeps one resolution from its patch embedding to its last
layer, but the fusion and the heads want a pyramid. A reassemble makes one.
Each tapped map becomes its own level: projected (DPT projects with a `1x1`
conv to the level's width), then resampled to the level's resolution by a
transposed conv (a learned upsample), a strided conv, or not at all.

DPT's reassemble upsamples the finest tap ×4 and the next ×2, keeps the third,
and halves the coarsest with a stride-2 conv. On a patch-14 ViT its levels sit
at strides 7/2, 7, 14 and 28: each level half the resolution of the one before,
as a conv net's stages are. A conv net's taps are a pyramid already, and a
YOLO model has no reassemble.
