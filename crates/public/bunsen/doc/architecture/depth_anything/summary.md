**Depth Anything** is DPT's depth model on a DINOv2 encoder, and a line of
releases that change its training more than its layers. [DPT][ref:ranftl2021dpt]
made a vision transformer a dense predictor: four of its layers reassembled into
a pyramid, refined top-down, and read by one map head. Depth Anything put that
model on DINOv2 and trained it on tens of millions of pseudo-labelled images. V2
trained its teacher on synthetic images and added metric heads, and Video Depth
Anything added frame attention to the fusion. bunsen builds V2 and Video Depth
Anything as one policy of three choices: the encoder's **size**, small, base or
large; the head's **output**, relative inverse depth or metres; and whether the
model is **temporal**, its fusion mixing a clip's frames.

model = lower(DPT(DINOv2(size)), output, temporal)

Every release is the dense model on a vision transformer ([The Dense-Prediction
Algebra][mp:dense_prediction_algebra]). The mechanisms are the dense pages': the
reassemble and refine of [Pyramid Fusion][mp:pyramid_fusion], the map head of
[Dense Heads][mp:dense_heads], the tails of [Depth Outputs][mp:depth_outputs]
and the four sites of [Frame Attention][mp:frame_attention].
