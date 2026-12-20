A feature map is a grid of channel vectors: a batch of maps, each `channels ×
height × width`. A **step** is one function from a map to a map that states
its channels and geometry before it runs: the input channels it requires (or
any), the channels it returns, its stride, and the resolution it returns for a
given input's. A **sequence** is steps run in order, checked when it is built:
each step that requires channels is given them by the steps before it.

seq = stepₙ ∘ ⋯ ∘ step₂ ∘ step₁

Three kinds of step hold sequences of their own: a **residual** adds a path's
output back to its input, an **aggregation** concatenates a chain's maps with a
bypass and fuses them, and a **drop** regularizes its steps' output. So the
algebra nests. A conv net's unit is a residual whose path holds a drop, and a
detector's cross-stage block is an aggregation whose chain holds residuals.

Every map-to-map part of bunsen's image models is a sequence: a conv net's
stem, stem pool and stages; a reassemble's projections; a pyramid fusion's
laterals and fuses; a head's towers and refines. One algebra serves the conv
nets of part I and the dense models of part V.
