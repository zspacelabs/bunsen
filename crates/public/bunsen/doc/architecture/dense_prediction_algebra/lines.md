### Two lines, one model

The two families in bunsen fill the same four parts:

| part | YOLO (v8, 11, 26) | DPT: Depth Anything V2, Video Depth Anything |
|---|---|---|
| backbone | the YOLO classifier's conv net, headless | a [DINOv2][ref:oquab2023dinov2] ViT, headless, its maps through its final norm |
| taps | the last three stages: strides 8, 16, 32 | four transformer layers, all at the patch stride `p` |
| reassemble | none | ×4, ×2, ×1, ×½: strides `p / 4` to `2p` |
| fusion | top-down, then bottom-up, concatenating; a semantic segmenter's top-down only | DPT's refine: one top-down pass that adds |
| heads | towers; with masks, a prototype map head; a class map head; a fused depth head | one map head, at the input's resolution |
| sets | detection: `boxes`, `classes` at 8, 16, 32; instance masks: `mask_coefficients` at 8, 16, 32, `prototypes` at 4; semantic: `classes` at 8; depth: `depth` at 4 | `depth` at 1 |

The YOLO line changes its parts' contents across generations (the units inside
its aggregations, the head's box encoding, YOLO26's second copy of the towers).
Its tasks change little but the heads: detection, instance and semantic
segmentation, and depth all build on one body, the semantic segmenter's
without the bottom-up pass. Masks, class maps and depth are YOLO26's.

[Depth Anything V2][ref:yang2024dav2] is DPT's model on DINOv2, with a
relative or a metric depth head. [Video Depth Anything][ref:chen2025vda] adds
frame attentions to the fusion, so its
batch is clips of frames, and it also runs a frame at a time, attending to the
cached features of earlier frames
([Frame Attention][mp:frame_attention/stream]). [YOLO][mp:yolo] and
[Depth Anything][mp:depth_anything] tell the two lines as generations of a
policy.
