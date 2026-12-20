### One model, three choices

Every release bunsen builds is one model, lowered from the three choices. The
encoder is DINOv2's at the release's size: a class token, layer scale, 14-pixel
patches at 518 pixels, a 37 × 37 grid. Its four taps each pass through the
encoder's final norm, lose the class token, and are reassembled ×4, ×2, ×1 and
×½, to levels at strides 7/2, 7, 14 and 28. The size sets the taps and the
widths:

| size | encoder | taps, by layer | reassembled widths | fusion | parameters, V2 and video |
|---|---|---|---|---|---|
| small | ViT-S/14: 384 wide, 12 layers of 6 heads | 3, 6, 9, 12 | 48, 96, 192, 384 | 64 | 24.8M, 28.4M |
| base | ViT-B/14: 768 wide, 12 layers of 12 heads | 3, 6, 9, 12 | 96, 192, 384, 768 | 128 | 97.5M, 113.1M |
| large | ViT-L/14: 1024 wide, 24 layers of 16 heads | 5, 12, 18, 24 | 256, 512, 1024, 1024 | 256 | 335.3M, 381.8M |

The large model taps DPT-Large's layers. The fusion is DPT's at the fusion
width, and the head's first conv halves it; its hidden width is 32 at every
size.

![One model, three choices][fig:depth_anything_policy]

**One model, three choices.** The size picks the encoder and the widths. The
output picks the head's tail: a ReLU for relative inverse depth, a sigmoid times
20 m or 80 m for V2's metric models, a ReLU read in metres for Metric Video
Depth Anything. A temporal model fills four dashed sites with frame attentions
and reads clips of 32 frames; the rest of the model is the same.

The **output** is the head's last steps ([Depth Outputs][mp:depth_outputs]). A
V2 release's `config.json` names it, relative or metric, and a metric head's
largest depth. The **temporal** choice puts frame attentions at the two coarsest
levels and the two fusion steps below them, so a temporal model has at least
three levels, and a sigmoid head is refused for it: Video Depth Anything's head
ends in its ReLU, relative or in metres. Everything else, the encoder, the taps,
the reassemble, and the fusion's and the head's convs, has the same structure
with or without them.
