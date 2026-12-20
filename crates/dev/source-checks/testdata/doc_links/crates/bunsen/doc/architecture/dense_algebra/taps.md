### Backbone taps

A dense model reads its backbone at several **levels**, *each* a map with a
level's stride; see [the passes][mp:pyramid_fusion/passes] and
[the algebra][mp:dense_algebra], after [He et al. 2016][ref:he2016] [ref:lin2017fpn].

![Taps on a backbone][fig:dense_taps]

**Taps.** Each stage's output is a level, as in [Lin et al. 2017][ref:lin2017fpn].

#### Strides

| level | stride |
|-------|--------|
| `P3`  | 8      |
