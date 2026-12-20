### Merges and fuses

A step joins the resampled carried level to its own level in one of two ways:

- **add**: the two must have the same channels, which the fuse takes. The
  merge itself has no weights, and an add needs equal widths, which laterals
  usually provide. FPN, PAN and DPT add;
- **concatenate**, along the channels, the carried level first: the fuse takes
  the sum of the two widths and learns how to weigh them. The levels may keep
  widths of their own. YOLO concatenates, and needs no laterals.

The **fuse** is a sequence of steps over the merge, at the level's resolution
([The Map Algebra][mp:map_algebra]): a `3x3` conv in PAN's bottom-up pass, a
cross-stage aggregation in YOLO's passes, a residual conv unit and a `1x1`
conv in DPT's. Its output is the level's new value: the pass returns it, and
carries it on to the next step.

FPN as published differs there. It smooths each merged map with a `3x3` conv
for its output, but carries the sum, unsmoothed, on to the next level. A pass
carries what it returns, so a pass list puts the smoothing conv in the fuse,
and the next level reads the smoothed map. YOLO26's depth head builds a
feature pyramid of its own that way: `1x1` conv laterals to one width, then a
top-down pass of bilinear ×2 upsamples and adds, each sum fused by two `3x3`
convs.
