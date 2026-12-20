**YOLO** is the one-stage detector line: one pass of one network, a box and
class scores at every point of a grid. bunsen builds three of Ultralytics'
generations, YOLOv8, YOLO11 and YOLO26, and reads them as one policy of two
choices. The **generation** picks the layer tables: which units fill the
backbone's and the neck's cross-stage aggregations, and what the head's towers
predict. The **scale**, a size letter from n to x, multiplies the tables' depths
and widths. A dense YOLO model lowers to the dense model on a conv net: the YOLO
classifier's conv net, headless, tapped at strides 8, 16 and 32, fused top-down
then bottom-up, and read by heads.

model = lower(tables(generation), scale)

The four tasks share that body and differ in their heads: detection in every
generation; instance segmentation, semantic segmentation and depth in YOLO26.
The mechanisms each generation draws on are the dense pages': the aggregations
of [The Map Algebra][mp:map_algebra], the neck of [Pyramid
Fusion][mp:pyramid_fusion] and the towers of [Dense Heads][mp:dense_heads].
