### DPT's refine

DPT fuses its levels with **fusion blocks** after
[RefineNet][ref:lin2017refinenet], built of **residual conv units**: an
activation, a `3x3` conv, an activation, a `3x3` conv, plus the unit's input.
RefineNet took the unit from ResNet and removed its batch norms; in bunsen it
is a residual of two pre-activated convs ([The Map Algebra][mp:map_algebra]).
A block reads the coarser block's result and its own level. It runs the level
through one unit, adds the two, runs a second unit, upsamples, and projects
with a `1x1` conv, the **out-conv**. As a pass list:

- each level's lateral is a bias-free `3x3` conv to the fusion's width, then
  its block's first unit. The coarsest block has nothing to merge, so the
  coarsest lateral is that whole block: the conv, the second unit and the
  out-conv;
- one top-down pass: each step resizes the carried level to its neighbour's
  size (bilinear, corners aligned), adds the lateral, and fuses with the
  block's second unit and its out-conv.

![DPT's reassemble and refine][fig:dpt_refine]

**DPT's reassemble and refine.** Four layers of a ViT, all at the patch
stride `p`, become levels at `p / 4` to `2p`, the coarsest drawn at the top.
Each lateral projects its level to the fusion's width and runs one residual
conv unit (RCU); the top-down pass resizes the level above to this one's
size, adds, and runs the second unit and the out-conv. The dashed carry slot
is empty in DPT.

Two details differ from DPT's code in order, not in value. A block upsamples
its result and then projects it, where a pass list projects first (each fuse
ends in the out-conv) and the next step resizes. A bilinear interpolation's
weights sum to 1, so it commutes with a `1x1` conv, bias and all, and the two
orders differ by rounding alone. And the finest block's upsample, ×2, is not
the fusion's: its levels leave at their own resolutions, and the depth head's
first stage upsamples the finest ([Dense Heads][mp:dense_heads/maps]). DPT's
blocks upsample by 2; Depth Anything's resize to the next finer level's size,
which an odd side needs.

A step's **carry** holds steps over the resampled carried level, before the
merge, at the level's resolution. [Video Depth Anything][ref:chen2025vda]
fills it: a frame attention after the resize and before the add, in the two
coarsest steps, and another at the head of the two coarsest laterals. At those
four sites each position attends across its clip's frames
([Frame Attention][mp:frame_attention/clips]).
