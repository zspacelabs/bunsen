### Four tasks, one body

![One body, four tasks][fig:yolo_tasks]

**One body, four tasks.** Every dense YOLO model is the classifier's conv net,
headless, its last stage ending in SPPF (and, from YOLO11 on, C2PSA), tapped at
strides 8, 16 and 32, and a neck of two passes. The tasks differ in their heads,
and the semantic segmenter in its neck too: it stops after the top-down pass,
whose finest level its one head reads.

| task | generations | heads | sets, at their strides |
|---|---|---|---|
| detection | YOLOv8, YOLO11, YOLO26 | box and class towers | `boxes`, `classes`: 8, 16, 32 |
| instance segmentation | YOLO26 | the detector's, mask coefficient towers, a prototype map head | the detector's; `mask_coefficients`: 8, 16, 32; `prototypes`: 4 |
| semantic segmentation | YOLO26 | a class map head on the finest level | `classes`: 8 |
| depth | YOLO26 | a fused head: a top-down pass of its own, then a map head | `depth`: 4 |

An instance segmenter is a detector with two more sets, so bunsen builds it with
the detector's policy, given a count of mask coefficients; its towers come
twice, as the detector's do. The depth head fuses the neck's levels again before
its map head, adding where the neck concatenates, at a width that is the same at
every size. [Dense Heads][mp:dense_heads] covers the towers, the map heads and
the fused head; [Mask Prototypes][mp:mask_prototypes], [Class
Maps][mp:class_maps] and [Depth Outputs][mp:depth_outputs] cover what the sets
hold. Every task's model is the same dense model, so a new task is a new head
table, not a new model.
