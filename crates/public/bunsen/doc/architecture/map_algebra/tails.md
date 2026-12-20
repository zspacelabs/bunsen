### Regression tails

A map head's last steps turn raw values into the quantity its map holds. Two
step kinds do that, both keeping the map's shape:

- **exp affine**: `exp(a_c · clamp(x) + b_c)` for each channel `c`, the clamp
  optional. A regression in log space, made positive, with a learned scale and
  shift per channel to calibrate it, built as the plain `exp`: `a = 1`,
  `b = 0`. YOLO26's depth head ends in a `1x1` conv to one channel and an exp
  affine, its input clamped to `[-4, 5]`.
- **scale**: every value times one constant, which is configuration, not a
  weight. After a sigmoid it bounds a regression to `(0, s)`: a metric
  Depth Anything V2 head ends in a `1x1` conv to one channel, a sigmoid, and a
  scale by its maximum depth in metres.

They are steps, not heads, so a head's tail is a sequence like any other.
[Depth Outputs][mp:depth_outputs] covers what each kind of depth means.
