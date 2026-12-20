### Reassemble

A **reassemble** turns maps into levels, one level per map: each map through a
**projection**, a sequence of steps, then a resample to its level's
resolution, or none. Unlike a fusion, it mixes nothing across levels: each
level is made from its own map alone.

[DPT][ref:ranftl2021dpt]'s reassemble has three stages. *Read* handles the
class token: it drops it, adds it to every patch token, or concatenates it to
each and projects back. *Concatenate* lays the patch tokens out on the patch
grid. *Resample* projects each map with a `1x1` conv to its level's width,
then resamples it. Depth Anything drops the token, and in bunsen the
backbone's taps drop it and lay out the maps, so the reassemble is the last
stage alone: a `1x1` conv, then a ×4 or ×2 transposed conv, nothing, or a
stride-2 `3x3` conv.

A level's stride is its map's, times the projection's stride, times the
resample's scale: `1/k` for an exact upsample by `k`, `k` for steps of stride
`k`, 1 for none. With DPT's ×4, ×2, ×1 and ×½ on maps at the patch stride `p`,
the levels sit at `p / 4`, `p / 2`, `p` and `2p`: 7/2, 7, 14 and 28 on a
patch-14 ViT, each half the resolution of the one before, as a conv net's
stages are. Every map after the reassemble inherits these strides, down to
the heads' sets and the decoders that read them, and bunsen keeps them exact
([exact strides][mp:dense_prediction_algebra/strides]). So a reassemble
refuses a resample with no exact scale, such as a resize or an interpolation by
a factor that is not whole. The ×½ is nominal, as every stride-2 conv's is: an
odd side rounds up, and the fusion's resize absorbs it.
