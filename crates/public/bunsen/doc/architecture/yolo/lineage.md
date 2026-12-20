### From one grid to anchor-free levels

[YOLO][ref:redmon2016yolo] made detection a single regression. It divides the
image into an S × S grid, and the cell that holds an object's centre is
responsible for it: each cell predicts B boxes, each with a confidence, and one
set of class probabilities. On PASCAL VOC, S = 7, B = 2 and 20 classes make a 7
× 7 × 30 output, from one evaluation of 24 conv layers and two fully connected
layers, at 45 frames a second. Where a two-stage detector proposes regions and
classifies each, YOLO looks once. Its limits were the grid's: two boxes and one
class per cell, so it struggled with small objects in groups, and coarse
features for every box.

The line since has kept the one stage and loosened the grid. Boxes came to be
predicted as offsets from prior shapes, anchors, and on several levels of a
feature pyramid, each grid as fine as its objects. YOLOv8 drops the anchors:
every point of every level predicts its distances to the four sides of a box
([Decoding][mp:dense_heads/decode]), and a class tower scores each point.
Several points fire on one object, and suppression keeps one, until YOLO26's
second head learns to fire once.
