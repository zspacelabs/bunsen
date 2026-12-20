### Named sets of maps

The model's output is a list of **sets**, each head's in turn, each a list of
maps: one per level for a tower set, one for a map head. A set has a name
(`boxes`, `classes`, `prototypes`, `depth`), unique across the model's heads,
and its maps have their strides. The maps are raw: box regressions before
decoding, class logits before the sigmoid, mask coefficients before they meet
the prototypes.

What the sets mean is the model card's to say, per task: a detector's box and
class sets, how its boxes decode and how detections are selected, and for a
segmenting detector its mask sets; a semantic segmenter's class set; a depth
model's depth set and the kind of depth it holds. A decoder outside the model
takes the sets it needs by name. So one model can serve several decodes (a
YOLO26 detector carries two copies of its box and class towers, one for each
of its two ways of selecting detections), and a new task is a new set and a new
decoder, not a new model.
