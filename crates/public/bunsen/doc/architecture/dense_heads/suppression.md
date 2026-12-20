### Greedy suppression and its fixed point

A head trained with a **one-to-many** assignment fires at several points per
object: in training, every point near an object's centre that predicted it
well was told to predict it. So a detector of that kind finds each object
several times, and its selection must keep one box of each.

**Greedy non-maximum suppression** (NMS) does it. Each point takes its best
class and that class's score, and the points above a confidence threshold are
the candidates. Their **overlap** is the intersection of two boxes over their
union. Walk the candidates best first, and keep each one unless a kept, better
candidate of its class overlaps it by more than a threshold. Greedy NMS is
sequential: a candidate's fate depends on the decisions about every better
one, so it runs one candidate at a time.

The same rule, applied to every candidate at once, runs on the device. Let S
be the **suppression matrix**: Sᵢⱼ = 1 when candidate i is better than j, of
its class, and overlaps it by more than the threshold. Start with every
candidate kept, and in each round keep a candidate unless a kept candidate
suppresses it:

kₜ₊₁ = c ∧ ¬(kₜ S > 0)

where c marks the candidates. Each round is one product of a vector and the
matrix. Its fixed point is the greedy result. The best candidate has nothing
better, so round 1 settles it; a candidate's rule reads only the better ones,
so once those are settled, the next round settles it too. After r rounds the r
best are final, and the greedy decisions satisfy the rule, so the iteration
stops at them, at most one round per candidate. Most chains of overlapping
boxes are short, and a few rounds suffice. One round alone suppresses by every
better box, even one that was itself suppressed, and removes too many. This
is [Cluster-NMS][ref:zheng2022cluster].

![Suppression rounds over a chain of five boxes][fig:suppression_rounds]

**Suppression rounds over a chain of five boxes.** Five candidates of one
class, best first, each overlapping the next: the suppression matrix has a
mark above its diagonal for each overlapping pair. Every round keeps a
candidate unless a candidate kept in the round before suppresses it. Round 1
keeps only A, round 2 brings back C, D and E, and each round settles one more
candidate (the shaded prefix) until round 5 repeats round 4: A, C and E, the
greedy result.

The candidates are each image's best points, a fixed number of them, before
the threshold. The matrix compares every pair, so its cost is the square of
that number, and the selection is exact when no more points than that pass
the threshold. After the rounds, the kept candidates are read back, best first,
up to a cap.
