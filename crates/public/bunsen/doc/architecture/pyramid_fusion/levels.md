### Levels and laterals

A **pyramid** is a list of maps, finest first, each a **level** with channels
and a stride of its own. In every published neck each level has twice the
stride of the one before: 8, 16 and 32 for YOLO, `p / 4` to `2p` for DPT on a
ViT of patch `p`. The fusion fixes no ratio. It reads the levels' sizes when
it runs, and each step's resample must bring the carried level to the size of
the level it meets. The channels are fixed when the fusion is built: it states
each level's channels in and out, and building it checks every lateral,
resample, merge and fuse against the channels that reach it. A mismatch is a
configuration error that names its lateral or pass, never a shape error in a
forward.

A **lateral** is one level's own sequence of steps, run before any pass, at
the level's resolution. A fusion has one per level, or none. Its first use is
width. A backbone's levels widen with depth (a ResNet's from 256 channels to
2048), and an add needs equal widths, so the laterals of
[FPN][ref:lin2017fpn] are `1x1` convs to one width, 256. Its second use is
refinement: a DPT lateral is a `3x3` conv to the fusion's width, then a
residual conv unit. A neck that concatenates needs no common width, and
YOLO's has no laterals at all.
