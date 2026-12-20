### Video Depth Anything

**Design.** Depth Anything V2's encoder and head, with four frame attentions in
the fusion: at the head of the two coarsest laterals, and in the carry of the
two coarsest fusion steps ([clips and windows][mp:frame_attention/clips]). The
model reads clips of 32 frames, and only its frame attentions see more than one.
A clip of any length runs as windows, each re-feeding two keyframes and the last
window's final eight frames, aligned and blended into one sequence of maps
([windows of a clip][mp:depth_outputs/video]). A stream runs a frame at a time
against a cache of earlier frames ([the streaming frame
cache][mp:frame_attention/stream]). The relative models end in V2's ReLU; Metric
Video Depth Anything keeps the ReLU and gives metres, with no largest depth
([the ReLU heads][mp:depth_outputs/relu]).

**Why.** A model of single images flickers on video: each frame's depth has its
own scale and shift. [Video Depth Anything][ref:chen2025vda] freezes V2's
encoder and trains the head alone, its frame attentions new, on 730K video
frames with depth labels and 0.62 million unlabelled images pseudo-labelled as
V2's were, so single images keep V2's quality. A **temporal gradient matching**
loss asks that the change of depth at each position from one frame to the next
match the labels' change, |dᵢ₊₁ − dᵢ| against |gᵢ₊₁ − gᵢ|, with no optical flow.
The keyframes keep a clip of minutes on one scale. The streaming mode and the
metric models came after the paper, in upstream's releases: the metric models
trained on Virtual KITTI and IRS, and the stream run with no training of its
own, at a cost in accuracy (δ₁, the share of pixels within 25% of the truth,
falls from 0.926 to 0.836 on ScanNet).
