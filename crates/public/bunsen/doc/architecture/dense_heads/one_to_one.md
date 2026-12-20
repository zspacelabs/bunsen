### One-to-one heads without NMS

The duplicates that suppression removes come from training, and training can
remove them instead. A **one-to-one** assignment names a single point per
object as its positive and every other point a negative, so the head learns to
score the duplicates low, and the selection needs no suppression: it takes the
**top-k**, the best scores. It costs the
same whatever the image holds, and it has no overlap threshold to tune. But one
positive per object is little to learn from, and a head trained that way alone
learns slowly.

[YOLOv10][ref:wang2024yolov10] trains both: **dual assignment** gives the
model two heads of the same structure over one backbone and neck, one assigned
one-to-many for its rich supervision, the other one-to-one. A consistent
matching metric makes the one-to-one head's positive the point the
one-to-many head ranks best. At inference only the one-to-one head runs, and
NMS is gone.

YOLO26 ships both heads: its box and class towers twice, as the sets `boxes`
and `classes` (and its segmenter's `mask_coefficients`), and a second copy of
each, trained one-to-one, `boxes_one_to_one` and the like. Its model card names
two ways to select: top-k on the second copy, the default, and suppression on
the first. The two copies share the body, so the model runs once for either.

The top-k selection is over pairs of a point and a class: the k best pairs,
where k is the fewer of a cap and the points, best first, then those above the
confidence threshold. Unlike suppression, a point can appear under several
classes. It takes two sorts: the k points with the best best-class scores,
then the k best pairs among their k · classes. A pair outside those points
cannot outrank k pairs inside them, since each of the k points' best pair
already scores higher.
