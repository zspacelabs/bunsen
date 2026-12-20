A segmenting detector gives each detection an **instance mask**: the pixels of
its object, apart from every other object, of its class or not. A mask at every
grid point would be a map per point. [YOLACT][ref:bolya2019yolact] splits the
work in two. A map head returns k **prototypes**, maps over the whole image
that every detection shares; one more tower set returns k **mask
coefficients** at every grid point. A detection's mask is its point's
coefficients' combination of the prototypes, through a sigmoid, cut to its box:

mask(y, x) = σ(Σᵢ cᵢ · Pᵢ(y, x)) > ½, for (x, y) inside the box

The image's work is done once, in the prototypes; a detection adds k numbers,
and only the selected detections are assembled.
