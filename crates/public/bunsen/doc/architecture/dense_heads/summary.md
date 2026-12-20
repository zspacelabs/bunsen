A **head** is where a dense model stops. It reads the fused levels and returns
named sets of raw maps, each map at a stride of the input. It is one of three
kinds: **towers**, a sequence of steps on every level, one map per level; a
**map head**, one map from all the levels, raised stage by stage toward the
input's resolution; and a **fused head**, a pyramid fusion of its own, then
heads over its levels.

A detector's maps are not yet detections. Its box towers give, at every **grid
point** of every level, the distances to the four sides of a box, as numbers or
as distributions over a few bins; its class towers give a logit per class. A
decoder outside the model makes each point a box and scores it, then
**selects**: one box per object, out of thousands of points.

detections = select(decode(boxes), σ(classes))

How a detector selects depends on how its head was trained. A head trained to
fire at several points per object needs **suppression**, which keeps a box
only if no better box of its class overlaps it. A head trained to fire at one
point per object needs only its best scores, the **top-k**. YOLO26 carries a
head of each kind.
