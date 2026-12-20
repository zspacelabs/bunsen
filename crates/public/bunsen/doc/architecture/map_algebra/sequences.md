### Sequences

A sequence's geometry folds from its steps'. Its stride is their product, its
output resolution each step's applied in turn, and its channels thread
through: a step that takes any channels passes the running count on, and a
step that requires a count must be given it. Building a sequence checks this:
it isn't empty, and no step is given channels other than those it requires. A
channel mismatch is a configuration error that names its step, never a shape
error in the middle of a forward. A sequence of steps that all take any
channels, a run of pools, fixes them only when it meets its input.

A sequence can also return its **taps**, every step's output in order, which
is what an aggregation that keeps all its chain's maps reads.

Each step has a **regularizer site**, where a drop acts: between a conv block's
norm and its activation (split attention's grouped conv's alike), on the
output of a pre-activated conv, a scale split or a selective kernel, and on
any other step's output. A sequence's site is its last step's.

A 1D map, `channels × length`, has a sequence and a step of its own, with one
kind, the conv block: the conv stems of Whisper's and Voxtral's audio encoders
are such sequences.
