### Decode: points to boxes

A detector's box and class sets have a map per level, and every cell of every
level is a **grid point**. The point of cell (i, j), on a level of stride s,
sits at the cell's centre, in input pixels:

(x, y) = ((j + ½) · s, (i + ½) · s)

There are no anchor boxes, preset shapes for each point to adjust: the point
and its level's stride are all the prior a box has. Following
[FCOS][ref:tian2019fcos], the box tower gives the point's distances to the four
sides of its box, left, top, right and bottom, in the level's cells, and the
box is

box = (x − l · s, y − t · s, x + r · s, y + b · s)

So one tower output means a box twice as large one level coarser, and each
level's towers can learn distances of a few cells. A distance is the
tower's output itself, one channel per side (YOLO26), or the expectation of a
distribution over bins ([distributions][mp:dense_heads/distances]).

The decoder flattens every level's points into one list, finest first, each
level row by row, so a point's index names its level and cell. The class maps
flatten in the same order and pass through a sigmoid: each class scores on its
own, with no softmax across them. Each further set, such as the mask
coefficients, flattens the same way, so a selected point's index reads its
values too. A grid point needs a whole stride, and a decoder refuses a level
at a fraction ([exact strides][mp:dense_prediction_algebra/strides]). The boxes
come out in the input's pixels, and the eval transform's geometry maps them
back to the source image, out of a letterbox.
