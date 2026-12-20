### The bounded metric head

Depth Anything V2's metric models end the DPT depth head
([map heads][mp:dense_heads/maps]) in a sigmoid, then a scale by the largest
depth they give, m:

Z = m · σ(x), in metres

The largest depth is 20 m for the indoor models and 80 m for the outdoor
ones. Whatever x is, the depth lies in (0, m): the head cannot answer past its
kind of scene's farthest, and a farther surface saturates at the bound. A step
in x moves the depth most at the middle of the range, by at most m / 4 per
unit (σ′ ≤ ¼), and less toward either end, where the sigmoid flattens.

The scale is configuration, not a weight: a step with no parameters
([regression tails][mp:map_algebra/tails]). The relative models' head is the
same head, a ReLU in the sigmoid's place and no scale.
