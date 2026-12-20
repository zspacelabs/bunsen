### Steps and their kinds

A step answers four questions without running: the input channels it requires
(none, for a step that takes any, such as a pool, a pad or an activation), the
channels it returns for an input's, its stride on each axis, and its output
resolution for an input resolution, or a refusal when a window doesn't fit.
The kinds are a closed set:

| kind | what it computes | channels | stride |
|---|---|---|---|
| conv block | a conv, a norm and an activation, the norm after the conv or, pre-activated, before it | in → out | the conv's |
| norm and activation | a norm then an activation, or an activation alone | kept | 1 |
| pool | a max or average pool: explicit, asymmetric or SAME padding, ceil mode | any, kept | the pool's |
| pad, blur | a constant pad; a binomial blur that strides | any, kept | 1; the blur's |
| channel attention | a gate per channel: squeeze-excite or ECA | kept | 1 |
| spatial self-attention | attention over the map's positions | kept | 1 |
| frame self-attention | attention over a clip's frames, at each position | kept | 1 |
| spatial mixer | a scale split, split attention, a selective kernel | in → out | the mixer's |
| residual, aggregation, drop | sequences of their own, below | their parts' | their parts' |
| exp affine, scale | a regression's tail, below | kept | 1 |

A **frame attention** reads the batch differently from every other kind: as
clips, consecutive maps a clip's frames, each position attending over its own
clip's frames. It keeps each map's shape, so it is a step
like any other and goes wherever a sequence does: Video Depth Anything puts
frame attentions in its fusion. A forward can hand each frame attention it
meets, nested ones included, to a runner of the caller's, in forward order,
which is how a model runs one frame at a time against the cached features of
earlier frames. [Frame Attention][mp:frame_attention] covers it.
