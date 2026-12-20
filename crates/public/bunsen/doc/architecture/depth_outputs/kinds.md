### Relative and metric depth

**Depth** Z is distance along the camera's axis. One image does not fix it: a
scene twice the size and twice as far looks the same, and datasets differ in
cameras, units and baselines. A **relative** model gives up the scale and
learns what an image does show: which surfaces are nearer, and how depth
changes across them. It predicts **inverse depth** 1 / Z, the quantity stereo
measures: a point's **disparity** between two views is the baseline times the
focal length over Z. Inverse depth stays bounded where depth does not: the sky
has inverse depth 0. Many datasets give it only up to a scale, and some up to
a shift as well, set by an unknown baseline and their post-processing
([MiDaS][ref:ranftl2020midas]).

A relative map is **affine-invariant**: it is right if some s > 0 and t make
s · d + t the true inverse depth. Which pixel is nearer holds, and so do the
ratios of differences of its values; the values themselves do not, and
neither does a ratio of two depths. A shift of inverse depth is no scale of
depth, since Z = 1 / (s · d + t): without t, a relative map cannot be read in
metres by one factor.

A **metric** model predicts Z in metres. That takes knowledge of the camera,
which such a model learns from its training data, often for one kind of scene:
[Depth Anything V2][ref:yang2024dav2]'s metric models come as an indoor and an
outdoor pair. The card's depth kind is one of two:

| kind | values | unit | near | models |
|---|---|---|---|---|
| metric | Z | metres | small | YOLO26's depth estimators; Depth Anything V2's metric models; Metric Video Depth Anything |
| relative inverse | s / Z + t | none | large | Depth Anything V2; Video Depth Anything |

A relative inverse map is 0 or near it at the farthest the model sees. Depth
itself up to a scale and a shift, near small, is a third kind that no model in
bunsen gives.
