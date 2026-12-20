### Necks as pass lists

Every neck here is a pass list. The laterals run once, before the first pass:

| neck | laterals | passes | resample | merge | fuse |
|---|---|---|---|---|---|
| [FPN][ref:lin2017fpn] | a `1x1` conv to one width | top-down | nearest ×2 | add | a `3x3` conv |
| [PAN][ref:liu2018panet] | FPN's | FPN's, then bottom-up | bottom-up: a stride-2 `3x3` conv | add | bottom-up: a `3x3` conv |
| YOLO: detection, instance masks, depth | none | top-down, then bottom-up | nearest ×2; bottom-up: a stride-2 `3x3` conv | concatenate | a cross-stage aggregation |
| YOLO: semantic segmentation | none | top-down | nearest ×2 | concatenate | a cross-stage aggregation |
| YOLO26's depth head | a `1x1` conv to one width | top-down | bilinear ×2 | add | two `3x3` convs |
| [DPT][ref:ranftl2021dpt] | a `3x3` conv to one width, a residual conv unit | top-down | a bilinear resize to the neighbour's size | add | a residual conv unit, a `1x1` conv |

YOLO's convs are conv blocks, each a conv, a batch norm and an activation.
Its detector, instance segmenter and depth estimator share one neck, PAN with
concatenations, over the last three stages of a conv net. Its semantic
segmenter stops after the top-down pass, so its coarsest level is the
backbone's own, and its head reads the finest. The depth estimator then fuses
the neck's levels again, in its head: a fusion inside a head reads the levels
the model's fusion returned, as any head does
([Dense Heads][mp:dense_heads/fused]).

The rows differ in parts, not in shape: a list of passes over the levels,
each step a resample, a merge and a fuse. A new neck is a new row, built from
the same steps.
