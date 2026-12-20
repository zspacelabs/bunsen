### Clips and windows

The block's batch is **clips** of a fixed number of frames, its **window** T:
consecutive maps are one clip's frames, in order, and the batch holds clips · T
maps. T belongs to the block, not to its input. The table has T rows, and a
batch that is not whole clips is refused, so a model reads clips of exactly T
frames, 32 for Video Depth Anything. Every frame attention of a model reads the
same clips, so they share one window, which is the model's; a model of single
images has none.

Everything else in the model sees frames alone. A clip's frames go through the
backbone and the reassemble as a batch of images, and the frame attentions are
the only places they meet. So the backbone, the reassemble and the heads can run
a window a few frames at a time, to bound memory, while the fusion sees the
whole window at once.

Video Depth Anything puts four frame attentions in DPT's fusion ([DPT's
refine][mp:pyramid_fusion/refine]). Two open the two coarsest laterals, before
their `3x3` convs, and mix the encoder's own features. Two fill the carry slots
of the two coarsest fusion steps, on the coarser level after its resize and
before the add, and mix what the fusion has made of the coarse levels before it
reaches the next finer one.

A clip of any length runs as **windows** of T frames, the last filled out with
the clip's last frame repeated. A window's frames see only each other.
