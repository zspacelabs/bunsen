### Resamples

A step's resample brings the carried level to its neighbour's resolution: up
in a top-down pass, down in a bottom-up one. It is one of five kinds:

| resample | what it computes | weights | used by |
|---|---|---|---|
| nearest upsample | each value fills a `k × k` block | none | FPN, YOLO: ×2 |
| interpolation | by a scale factor, each side `⌊side · k⌋`, in any mode, corners aligned or not | none | YOLO26's depth head: bilinear ×2 |
| resize | to a size given when it runs: the neighbour's | none | DPT |
| transposed conv | kernel and stride `k`, unpadded: a learned ×`k` | yes | DPT's reassemble |
| steps | a sequence of steps: a stride-2 `3x3` conv | yes | PAN, YOLO: bottom-up |

A fixed factor fits only when the neighbour is exactly that multiple. A
stride-2 conv takes an odd side `n` to `(n + 1) / 2`: on a 518-pixel image,
DPT's coarsest level has 19 rows to the next level's 37, and twice 19 misses 37
by one. So DPT resizes to the neighbour's size. A resize to the input image's
size exists too, for heads; a pass refuses it, since a step always meets a
level.

An **exact** resample states what it does to a map's stride. An upsample by
whole factors (a nearest upsample, an interpolation by whole factors, a
transposed conv whose kernel is its stride) divides the stride by its factor,
and a sequence of steps multiplies it by their stride. A pass needs no exact
resample, since its levels leave it at the strides they came in with. A
reassemble does.
