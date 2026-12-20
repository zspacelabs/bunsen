### The releases bunsen builds

bunsen knows 15 Depth Anything releases by name, each a release file checked
against its digest, at all three sizes:

| family | output | checkpoint | metric data |
|---|---|---|---|
| Depth Anything V2 | relative inverse depth | `transformers`' conversion: safetensors and a `config.json` | |
| Depth Anything V2, metric indoor | metres, to 20 | the same | Hypersim |
| Depth Anything V2, metric outdoor | metres, to 80 | the same | Virtual KITTI 2 |
| Video Depth Anything | relative inverse depth, over clips of 32 frames | upstream's `.pth`, in a geometry its build states | |
| Metric Video Depth Anything | metres, over clips of 32 frames | the same | Virtual KITTI and IRS |

Each line prepares its images as its own reference does, and a release
reproduces its reference only on the same input. Both resize to 518 pixels,
keeping the aspect ratio, each side a multiple of 14, and normalize by
ImageNet's mean and standard deviation. V2 resizes as `transformers` does: the
scale nearer 1 of the two sides', each side to its nearest multiple, bicubic, so
one side may end below 518, and its position table is resized to the grid. Video
Depth Anything resizes as upstream does: the larger scale, each side at least
518, OpenCV's bicubic without antialiasing, and its position table resampled by
a scale with an offset of 0.1, as upstream's DINOv2 does it. A 1080 × 1920 frame
goes in at 518 × 924 to both; a 375 × 500 image goes in at 392 × 518 to V2 and
at 518 × 686 to Video Depth Anything. The map comes back to the source by each
reference's resize, V2's bicubic and Video Depth Anything's bilinear ([back to
the source][mp:depth_outputs/source]).

Upstream releases more than bunsen builds: V1's models, relative and metric;
V2's own checkpoints, where bunsen reads the `transformers` conversions; and a
giant V2, listed and not yet released.
