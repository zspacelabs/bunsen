A backbone's levels see the image from different depths. A fine level is sharp
but shallow: each of its positions has seen a small patch through few layers.
A coarse level is deep but blurred. A **pyramid fusion** lets every level
borrow from the others. It runs optional **laterals**, each level's own steps,
then **passes**. A pass walks the levels one way, coarse to fine or fine to
coarse, and updates each level from the neighbour it came from, already
updated: a step **resamples** the carried level to its neighbour's
resolution, **merges** the two by an add or a concatenation, and **fuses** the
merge.

fusion = passₖ ∘ ⋯ ∘ pass₁ ∘ laterals

A fusion returns as many levels as it reads, each at its own resolution, so
fusions chain: a head can hold a fusion of its own over the levels of the
first. The published necks are pass lists. They differ in their laterals, in
how many passes run and which way, and in each step's resample, merge and
fuse: FPN is one top-down pass that adds, PAN adds a bottom-up pass, YOLO's
neck is PAN with concatenations, and DPT's refine is one top-down pass of
residual conv units. A vision transformer's maps share one resolution, and a
**reassemble** makes them a pyramid first.
